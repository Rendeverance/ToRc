/* rdma_shim.c - Minimal, zero-allocation libibverbs RC RDMA transport for ToRc two-machine pipeline (pipe.rs).
 *
 * Designed for native USB4 RDMA (thunderbolt_ibverbs, 1-2 rails) on Linux and portable to any
 * RoCEv2 / InfiniBand verbs device.
 *
 * Protocol:
 * - Both machines allocate 2 MiB-aligned THP-backed TX and RX double-buffers (2 slots x 16 MiB = 32 MiB each),
 *   which pipe_rdma partitions into an 8 x 4 MiB credit-controlled stream ring.
 * - Each active rail registers the same TX/RX buffers with its own PD so multi-rail striping is zero-copy.
 * - Transfers <= max_chunk (default 256 KiB): < 8 KiB alternate rails by rail_sel; 8 KiB..=max_chunk stripe
 *   synchronously across rails; > max_chunk dispatch across persistent per-rail TX threads.
 * - Completion polling tight-spins ibv_poll_cq() in userspace and falls back to short backoff + TCP liveness check.
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define TORC_RDMA_MAX_RAILS 4
#define TORC_RDMA_SLOTS     2
#define TORC_RDMA_SLOT_SIZE (16u * 1024u * 1024u)
#define TORC_RDMA_BUF_SIZE  (TORC_RDMA_SLOTS * TORC_RDMA_SLOT_SIZE)
#define TORC_RDMA_RQ_DEPTH  64
#define TORC_RDMA_SQ_DEPTH  128
#define TORC_RDMA_MAX_CHUNK (256u * 1024u)

typedef struct {
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint16_t mtu;
    uint32_t rkey[TORC_RDMA_SLOTS];
    uint64_t rx_addr[TORC_RDMA_SLOTS];
    uint8_t  gid[16];
} TorcRdmaRailInfo;

typedef struct {
    uint32_t magic;
    uint32_t n_rails;
    TorcRdmaRailInfo rails[TORC_RDMA_MAX_RAILS];
} TorcRdmaHandshake;

struct TorcRdmaCtx;

typedef struct {
    struct ibv_context *ctx;
    struct ibv_pd      *pd;
    struct ibv_cq      *scq;
    struct ibv_cq      *rcq;
    struct ibv_qp      *qp;
    struct ibv_mr      *tx_mr[TORC_RDMA_SLOTS];
    struct ibv_mr      *rx_mr[TORC_RDMA_SLOTS];
    uint8_t             port_num;
    int                 gid_index;
    enum ibv_mtu        mtu;
    uint32_t            local_psn;
    uint32_t            remote_rkey[TORC_RDMA_SLOTS];
    uint64_t            remote_rx_addr[TORC_RDMA_SLOTS];
    uint32_t            tx_pending;
    char                dev_name[64];
    /* Persistent async TX worker for parallel multi-rail prefill writes */
    struct TorcRdmaCtx *parent;
    int                 rail_idx;
    pthread_t           tx_thr;
    pthread_mutex_t     tx_mu;
    pthread_cond_t      tx_cv;
    int                 tx_thr_started;
    int                 tx_was_async;
    int                 tx_stop;
    int                 tx_busy;
    int                 tx_err;
    uint32_t            tx_slot;
    uint32_t            tx_start;
    uint32_t            tx_end;
    uint32_t            tx_imm;
} TorcRdmaRail;

typedef struct TorcRdmaCtx {
    int          n_rails;
    int          decode_dual;
    uint32_t     max_chunk;
    uint32_t     max_inline;
    uint8_t     *tx_buf;
    uint8_t     *rx_buf;
    TorcRdmaRail rails[TORC_RDMA_MAX_RAILS];
} TorcRdmaCtx;

static inline void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

static int find_roce_gid(struct ibv_context *ctx, uint8_t port_num, int gid_len,
                         const char *match_ipv4, union ibv_gid *out_gid) {
    struct in_addr want_ip;
    int has_ip = (match_ipv4 && match_ipv4[0] && inet_pton(AF_INET, match_ipv4, &want_ip) == 1);
    int fallback_idx = -1;
    union ibv_gid fallback_gid;
    memset(&fallback_gid, 0, sizeof(fallback_gid));

    for (int i = 0; i < gid_len; i++) {
        union ibv_gid g;
        if (ibv_query_gid(ctx, port_num, i, &g) != 0) continue;
        int all_zero = 1;
        for (int b = 0; b < 16; b++) {
            if (g.raw[b] != 0) { all_zero = 0; break; }
        }
        if (all_zero) continue;

        /* Check IPv4-mapped IPv6: ::ffff:a.b.c.d */
        int is_v4 = 1;
        for (int b = 0; b < 10; b++) { if (g.raw[b] != 0) is_v4 = 0; }
        if (g.raw[10] != 0xff || g.raw[11] != 0xff) is_v4 = 0;

        if (has_ip && is_v4 && memcmp(g.raw + 12, &want_ip.s_addr, 4) == 0) {
            *out_gid = g;
            return i;
        }
        if (is_v4 && fallback_idx < 0) {
            fallback_idx = i;
            fallback_gid = g;
        } else if (fallback_idx < 0 && i > 0) {
            fallback_idx = i;
            fallback_gid = g;
        }
    }
    if (fallback_idx >= 0) {
        *out_gid = fallback_gid;
        return fallback_idx;
    }
    if (gid_len > 0 && ibv_query_gid(ctx, port_num, 0, out_gid) == 0) {
        return 0;
    }
    return -1;
}

static int dev_matches_filter(const char *name, const char *filter) {
    if (!filter || !filter[0]) {
        return strncmp(name, "usb4_rdma", 9) == 0;
    }
    const char *p = filter;
    size_t nlen = strlen(name);
    while (*p) {
        while (*p == ',' || *p == ' ') p++;
        const char *e = p;
        while (*e && *e != ',' && *e != ' ') e++;
        size_t len = (size_t)(e - p);
        if (len == nlen && memcmp(name, p, len) == 0) return 1;
        p = e;
    }
    return 0;
}

static int post_dummy_recv(TorcRdmaRail *r) {
    struct ibv_recv_wr wr;
    struct ibv_recv_wr *bad = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = 0;
    wr.sg_list = NULL;
    wr.num_sge = 0;
    return ibv_post_recv(r->qp, &wr, &bad);
}

TorcRdmaCtx *torc_rdma_open(const char *dev_filter, const char *local_ipv4,
                            int max_rails, uint32_t max_chunk, int decode_dual,
                            TorcRdmaHandshake *local_hs) {
    int ndev = 0;
    struct ibv_device **list = ibv_get_device_list(&ndev);
    if (!list || ndev <= 0) {
        if (list) ibv_free_device_list(list);
        return NULL;
    }
    if (max_rails <= 0 || max_rails > TORC_RDMA_MAX_RAILS) max_rails = TORC_RDMA_MAX_RAILS;

    TorcRdmaCtx *c = (TorcRdmaCtx *)calloc(1, sizeof(TorcRdmaCtx));
    if (!c) {
        ibv_free_device_list(list);
        return NULL;
    }
    c->decode_dual = decode_dual ? 1 : 0;
    c->max_chunk = (max_chunk >= 4096 && max_chunk <= TORC_RDMA_SLOT_SIZE) ? max_chunk : TORC_RDMA_MAX_CHUNK;
    c->max_inline = 0;

    /* Align TX/RX double-buffers to 2 MiB and request Transparent Huge Pages before fault-in so
     * ib_umem_get() builds ~16 scatterlist entries (2 MiB each) instead of 8,192 4 KiB entries.
     * thunderbolt_ibverbs linearly walks the MR scatterlist per 4 KiB fragment; THP eliminates
     * the O(N) walk penalty (especially on slot 1 at +16 MiB offset). */
    const size_t buf_align = 2u * 1024u * 1024u;
    if (posix_memalign((void **)&c->tx_buf, buf_align, TORC_RDMA_BUF_SIZE) != 0 ||
        posix_memalign((void **)&c->rx_buf, buf_align, TORC_RDMA_BUF_SIZE) != 0) {
        free(c->tx_buf);
        free(c->rx_buf);
        free(c);
        ibv_free_device_list(list);
        return NULL;
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(c->tx_buf, TORC_RDMA_BUF_SIZE, MADV_HUGEPAGE);
    (void)madvise(c->rx_buf, TORC_RDMA_BUF_SIZE, MADV_HUGEPAGE);
#endif
    memset(c->tx_buf, 0, TORC_RDMA_BUF_SIZE);
    memset(c->rx_buf, 0, TORC_RDMA_BUF_SIZE);
    memset(local_hs, 0, sizeof(*local_hs));
    local_hs->magic = 0x54524432u; /* "TRD2" */

    /* Sort devices alphabetically by name (e.g. usb4_rdma0 before usb4_rdma1) so both machines
     * always pair matching physical/NHI rings even when sysfs/readdir order flips across reboots. */
    for (int a = 0; a < ndev; a++) {
        for (int b = a + 1; b < ndev; b++) {
            const char *na = ibv_get_device_name(list[a]);
            const char *nb = ibv_get_device_name(list[b]);
            if (na && nb && strcmp(na, nb) > 0) {
                struct ibv_device *tmp = list[a];
                list[a] = list[b];
                list[b] = tmp;
            }
        }
    }

    for (int i = 0; i < ndev && c->n_rails < max_rails; i++) {
        const char *dname = ibv_get_device_name(list[i]);
        if (!dname || !dev_matches_filter(dname, dev_filter)) continue;

        struct ibv_context *ctx = ibv_open_device(list[i]);
        if (!ctx) continue;

        struct ibv_port_attr pattr;
        if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) {
            ibv_close_device(ctx);
            continue;
        }
        union ibv_gid gid;
        int gid_idx = find_roce_gid(ctx, 1, pattr.gid_tbl_len, local_ipv4, &gid);
        if (gid_idx < 0) {
            ibv_close_device(ctx);
            continue;
        }
        struct ibv_pd *pd = ibv_alloc_pd(ctx);
        if (!pd) fprintf(stderr, "torc_rdma: %s ibv_alloc_pd failed: %s\n", dname, strerror(errno));
        struct ibv_cq *scq = pd ? ibv_create_cq(ctx, TORC_RDMA_SQ_DEPTH * 2, NULL, NULL, 0) : NULL;
        struct ibv_cq *rcq = scq ? ibv_create_cq(ctx, TORC_RDMA_RQ_DEPTH * 2, NULL, NULL, 0) : NULL;
        if (pd && (!scq || !rcq)) fprintf(stderr, "torc_rdma: %s ibv_create_cq failed: %s\n", dname, strerror(errno));
        int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        struct ibv_mr *tx_mrs[TORC_RDMA_SLOTS] = {0};
        struct ibv_mr *rx_mrs[TORC_RDMA_SLOTS] = {0};
        int mr_ok = (rcq != NULL);
        for (int s = 0; s < TORC_RDMA_SLOTS && mr_ok; s++) {
            size_t soff = (size_t)s * TORC_RDMA_SLOT_SIZE;
            tx_mrs[s] = ibv_reg_mr(pd, c->tx_buf + soff, TORC_RDMA_SLOT_SIZE, access);
            rx_mrs[s] = tx_mrs[s] ? ibv_reg_mr(pd, c->rx_buf + soff, TORC_RDMA_SLOT_SIZE, access) : NULL;
            if (!tx_mrs[s] || !rx_mrs[s]) {
                mr_ok = 0;
                fprintf(stderr, "torc_rdma: %s ibv_reg_mr(slot %d, %u MiB) failed: %s (check ulimit -l / RLIMIT_MEMLOCK)\n",
                        dname, s, TORC_RDMA_SLOT_SIZE / (1024u * 1024u), strerror(errno));
            }
        }

        struct ibv_qp_init_attr qia;
        memset(&qia, 0, sizeof(qia));
        qia.send_cq = scq;
        qia.recv_cq = rcq;
        qia.qp_type = IBV_QPT_RC;
        qia.sq_sig_all = 0;
        qia.cap.max_send_wr = TORC_RDMA_SQ_DEPTH;
        qia.cap.max_recv_wr = TORC_RDMA_RQ_DEPTH;
        qia.cap.max_send_sge = 1;
        qia.cap.max_recv_sge = 1;
        qia.cap.max_inline_data = 128;
        struct ibv_qp *qp = mr_ok ? ibv_create_qp(pd, &qia) : NULL;
        if (mr_ok && !qp) {
            qia.cap.max_inline_data = 0;
            qp = ibv_create_qp(pd, &qia);
        }
        if (mr_ok && !qp) fprintf(stderr, "torc_rdma: %s ibv_create_qp failed: %s\n", dname, strerror(errno));

        if (!qp) {
            for (int s = 0; s < TORC_RDMA_SLOTS; s++) {
                if (rx_mrs[s]) ibv_dereg_mr(rx_mrs[s]);
                if (tx_mrs[s]) ibv_dereg_mr(tx_mrs[s]);
            }
            if (rcq) ibv_destroy_cq(rcq);
            if (scq) ibv_destroy_cq(scq);
            if (pd) ibv_dealloc_pd(pd);
            ibv_close_device(ctx);
            continue;
        }

        /* RESET -> INIT */
        struct ibv_qp_attr qa;
        memset(&qa, 0, sizeof(qa));
        qa.qp_state = IBV_QPS_INIT;
        qa.pkey_index = 0;
        qa.port_num = 1;
        qa.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        if (ibv_modify_qp(qp, &qa,
                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            ibv_destroy_qp(qp);
            for (int s = 0; s < TORC_RDMA_SLOTS; s++) {
                if (rx_mrs[s]) ibv_dereg_mr(rx_mrs[s]);
                if (tx_mrs[s]) ibv_dereg_mr(tx_mrs[s]);
            }
            ibv_destroy_cq(rcq);
            ibv_destroy_cq(scq);
            ibv_dealloc_pd(pd);
            ibv_close_device(ctx);
            continue;
        }

        int ri = c->n_rails++;
        if (ri == 0 || qia.cap.max_inline_data < c->max_inline) {
            c->max_inline = qia.cap.max_inline_data;
        }
        TorcRdmaRail *r = &c->rails[ri];
        r->ctx = ctx;
        r->pd = pd;
        r->scq = scq;
        r->rcq = rcq;
        r->qp = qp;
        for (int s = 0; s < TORC_RDMA_SLOTS; s++) {
            r->tx_mr[s] = tx_mrs[s];
            r->rx_mr[s] = rx_mrs[s];
        }
        r->port_num = 1;
        r->gid_index = gid_idx;
        r->mtu = pattr.active_mtu;
        r->local_psn = 0x1000u + (uint32_t)(ri * 17);
        r->tx_pending = 0;
        snprintf(r->dev_name, sizeof(r->dev_name), "%s", dname);

        for (int k = 0; k < TORC_RDMA_RQ_DEPTH; k++) {
            post_dummy_recv(r);
        }

        TorcRdmaRailInfo *hi = &local_hs->rails[ri];
        hi->qpn = qp->qp_num;
        hi->psn = r->local_psn;
        hi->lid = pattr.lid;
        hi->mtu = (uint16_t)pattr.active_mtu;
        for (int s = 0; s < TORC_RDMA_SLOTS; s++) {
            hi->rkey[s] = rx_mrs[s]->rkey;
            hi->rx_addr[s] = (uint64_t)(uintptr_t)(c->rx_buf + (size_t)s * TORC_RDMA_SLOT_SIZE);
        }
        memcpy(hi->gid, gid.raw, 16);
    }

    ibv_free_device_list(list);
    if (c->n_rails == 0) {
        free(c->tx_buf);
        free(c->rx_buf);
        free(c);
        return NULL;
    }
    local_hs->n_rails = (uint32_t)c->n_rails;
    return c;
}

static void close_rail(TorcRdmaRail *r) {
    if (!r) return;
    if (r->tx_thr_started) {
        pthread_mutex_lock(&r->tx_mu);
        r->tx_stop = 1;
        pthread_cond_signal(&r->tx_cv);
        pthread_mutex_unlock(&r->tx_mu);
        pthread_join(r->tx_thr, NULL);
        pthread_cond_destroy(&r->tx_cv);
        pthread_mutex_destroy(&r->tx_mu);
        r->tx_thr_started = 0;
    }
    if (r->qp) {
        struct ibv_qp_attr attr;
        memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_ERR;
        (void)ibv_modify_qp(r->qp, &attr, IBV_QP_STATE);
        ibv_destroy_qp(r->qp);
    }
    for (int s = 0; s < TORC_RDMA_SLOTS; s++) {
        if (r->rx_mr[s]) ibv_dereg_mr(r->rx_mr[s]);
        if (r->tx_mr[s]) ibv_dereg_mr(r->tx_mr[s]);
    }
    if (r->rcq) ibv_destroy_cq(r->rcq);
    if (r->scq) ibv_destroy_cq(r->scq);
    if (r->pd) ibv_dealloc_pd(r->pd);
    if (r->ctx) ibv_close_device(r->ctx);
    memset(r, 0, sizeof(*r));
}

int torc_rdma_connect(TorcRdmaCtx *c, const TorcRdmaHandshake *remote_hs) {
    if (!c || !remote_hs || remote_hs->magic != 0x54524432u) return -1;
    int opened = c->n_rails;
    int active = opened;
    if ((int)remote_hs->n_rails < active) active = (int)remote_hs->n_rails;
    if (active <= 0) return -2;
    /* Release any locally opened rails beyond the negotiated count while tx_buf/rx_buf are still alive. */
    for (int i = active; i < opened; i++) {
        close_rail(&c->rails[i]);
    }
    c->n_rails = active;

    for (int i = 0; i < active; i++) {
        TorcRdmaRail *r = &c->rails[i];
        const TorcRdmaRailInfo *rem = &remote_hs->rails[i];
        for (int s = 0; s < TORC_RDMA_SLOTS; s++) {
            r->remote_rkey[s] = rem->rkey[s];
            r->remote_rx_addr[s] = rem->rx_addr[s];
        }

        enum ibv_mtu mtu = r->mtu;
        if ((enum ibv_mtu)rem->mtu < mtu) mtu = (enum ibv_mtu)rem->mtu;
        if (mtu < IBV_MTU_256) mtu = IBV_MTU_1024;

        /* INIT -> RTR */
        struct ibv_qp_attr qa;
        memset(&qa, 0, sizeof(qa));
        qa.qp_state = IBV_QPS_RTR;
        qa.path_mtu = mtu;
        qa.dest_qp_num = rem->qpn;
        qa.rq_psn = rem->psn;
        qa.max_dest_rd_atomic = 1;
        qa.min_rnr_timer = 12;
        qa.ah_attr.is_global = 1;
        qa.ah_attr.dlid = rem->lid;
        qa.ah_attr.sl = 0;
        qa.ah_attr.src_path_bits = 0;
        qa.ah_attr.port_num = r->port_num;
        qa.ah_attr.grh.sgid_index = (uint8_t)r->gid_index;
        qa.ah_attr.grh.hop_limit = 1;
        memcpy(qa.ah_attr.grh.dgid.raw, rem->gid, 16);

        if (ibv_modify_qp(r->qp, &qa,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                          IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            return -(10 + i);
        }

        /* RTR -> RTS */
        memset(&qa, 0, sizeof(qa));
        qa.qp_state = IBV_QPS_RTS;
        qa.timeout = 14;
        qa.retry_cnt = 7;
        qa.rnr_retry = 7;
        qa.sq_psn = r->local_psn;
        qa.max_rd_atomic = 1;
        if (ibv_modify_qp(r->qp, &qa,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            return -(20 + i);
        }
    }
    return active;
}

uint8_t *torc_rdma_tx_slot(TorcRdmaCtx *c, uint32_t slot) {
    return c->tx_buf + (size_t)(slot % TORC_RDMA_SLOTS) * TORC_RDMA_SLOT_SIZE;
}

uint8_t *torc_rdma_rx_slot(TorcRdmaCtx *c, uint32_t slot) {
    return c->rx_buf + (size_t)(slot % TORC_RDMA_SLOTS) * TORC_RDMA_SLOT_SIZE;
}

uint32_t torc_rdma_slot_size(void) {
    return TORC_RDMA_SLOT_SIZE;
}

const char *torc_rdma_rail_name(const TorcRdmaCtx *c, int rail) {
    if (!c || rail < 0 || rail >= c->n_rails) return "";
    return c->rails[rail].dev_name;
}

static int drain_scq(TorcRdmaRail *r, int wait_until_below) {
    struct ibv_wc wc[16];
    for (;;) {
        int n = ibv_poll_cq(r->scq, 16, wc);
        if (n < 0) return -1;
        for (int i = 0; i < n; i++) {
            if (wc[i].status != IBV_WC_SUCCESS) return -(int)wc[i].status - 100;
            if (r->tx_pending > 0) r->tx_pending--;
        }
        if ((int)r->tx_pending <= wait_until_below) return 0;
        cpu_relax();
    }
}

static int post_rail_range(TorcRdmaCtx *c, TorcRdmaRail *r, uint32_t slot,
                           uint32_t r_start, uint32_t r_end, uint32_t imm_data) {
    uint32_t sidx = slot % TORC_RDMA_SLOTS;
    size_t base_off = (size_t)sidx * TORC_RDMA_SLOT_SIZE;
    uint32_t lkey = r->tx_mr[sidx]->lkey;
    uint32_t rkey = r->remote_rkey[sidx];
    uint64_t raddr = r->remote_rx_addr[sidx];
    uint32_t chunk = c->max_chunk;
    if (r->tx_pending >= TORC_RDMA_SQ_DEPTH / 2) {
        int dr = drain_scq(r, TORC_RDMA_SQ_DEPTH / 4);
        if (dr < 0) return dr;
    }
    uint32_t off = r_start;
    enum { WR_BATCH = 64 };
    struct ibv_sge sges[WR_BATCH];
    struct ibv_send_wr wrs[WR_BATCH];
    do {
        int n = 0;
        int batch_has_last = 0;
        while (n < WR_BATCH) {
            uint32_t take = r_end - off;
            if (take > chunk) take = chunk;
            int is_last = (off + take >= r_end);

            sges[n].addr = (uint64_t)(uintptr_t)(c->tx_buf + base_off + off);
            sges[n].length = take;
            sges[n].lkey = lkey;

            memset(&wrs[n], 0, sizeof(wrs[n]));
            wrs[n].wr_id = (uint64_t)imm_data;
            wrs[n].sg_list = (take > 0) ? &sges[n] : NULL;
            wrs[n].num_sge = (take > 0) ? 1 : 0;
            wrs[n].opcode = is_last ? IBV_WR_RDMA_WRITE_WITH_IMM : IBV_WR_RDMA_WRITE;
            wrs[n].send_flags = (is_last ? IBV_SEND_SIGNALED : 0)
                              | ((take > 0 && take <= c->max_inline) ? IBV_SEND_INLINE : 0);
            if (is_last) wrs[n].imm_data = htonl(imm_data);
            wrs[n].wr.rdma.remote_addr = raddr + off;
            wrs[n].wr.rdma.rkey = rkey;
            if (n > 0) wrs[n - 1].next = &wrs[n];

            n++;
            off += take;
            if (is_last) {
                batch_has_last = 1;
                break;
            }
        }
        struct ibv_send_wr *bad = NULL;
        if (ibv_post_send(r->qp, &wrs[0], &bad) != 0) return -(30 + r->rail_idx);
        if (batch_has_last) r->tx_pending++;
    } while (off < r_end);
    return 0;
}

static void *rail_tx_worker(void *arg) {
    TorcRdmaRail *r = (TorcRdmaRail *)arg;
#ifdef __linux__
    /* Unpin from CPU 0 when TORC_PIN=1 pinned the main thread before RDMA init */
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 0; c < 64; c++) CPU_SET(c, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
#endif
    pthread_mutex_lock(&r->tx_mu);
    for (;;) {
        while (!r->tx_busy && !r->tx_stop) {
            pthread_cond_wait(&r->tx_cv, &r->tx_mu);
        }
        if (r->tx_stop) break;
        uint32_t slot = r->tx_slot;
        uint32_t r_start = r->tx_start;
        uint32_t r_end = r->tx_end;
        uint32_t imm = r->tx_imm;
        pthread_mutex_unlock(&r->tx_mu);

        int err = post_rail_range(r->parent, r, slot, r_start, r_end, imm);

        pthread_mutex_lock(&r->tx_mu);
        r->tx_err = err;
        r->tx_busy = 0;
        pthread_cond_signal(&r->tx_cv);
    }
    pthread_mutex_unlock(&r->tx_mu);
    return NULL;
}

static int ensure_rail_worker(TorcRdmaCtx *c, int ri) {
    TorcRdmaRail *r = &c->rails[ri];
    if (r->tx_thr_started) return 0;
    r->parent = c;
    r->rail_idx = ri;
    r->tx_stop = 0;
    r->tx_busy = 0;
    r->tx_err = 0;
    pthread_mutex_init(&r->tx_mu, NULL);
    pthread_cond_init(&r->tx_cv, NULL);
    if (pthread_create(&r->tx_thr, NULL, rail_tx_worker, r) != 0) {
        pthread_cond_destroy(&r->tx_cv);
        pthread_mutex_destroy(&r->tx_mu);
        return -1;
    }
    r->tx_thr_started = 1;
    return 0;
}

static int wait_rail_tx_idle(TorcRdmaRail *r) {
    if (!r->tx_was_async) return 0;
    pthread_mutex_lock(&r->tx_mu);
    while (r->tx_busy) {
        pthread_cond_wait(&r->tx_cv, &r->tx_mu);
    }
    int err = r->tx_err;
    r->tx_err = 0;
    r->tx_was_async = 0;
    pthread_mutex_unlock(&r->tx_mu);
    return err;
}

/* Post RDMA WRITE_WITH_IMM of `bytes` from tx_buf[slot] + offset -> remote rx_buf[slot] + offset.
 * Returns bitmask of rails that will deliver `imm_data` on peer (`1 << ri` for single-rail,
 * `(1 << used) - 1` for multi-rail striped writes), or < 0 on error. */
int torc_rdma_post_write_imm_at(TorcRdmaCtx *c, uint32_t slot, uint32_t offset, uint32_t bytes,
                                uint32_t imm_data, uint32_t rail_sel) {
    if (!c || offset > TORC_RDMA_SLOT_SIZE || bytes > TORC_RDMA_SLOT_SIZE - offset) return -1;
    uint32_t chunk = c->max_chunk;
    int nr = c->n_rails;

    if (bytes <= chunk) {
        if (c->decode_dual && nr > 1) {
            if (bytes < 8192u) {
                int ri = (int)(rail_sel % (uint32_t)nr);
                TorcRdmaRail *r = &c->rails[ri];
                if (r->tx_was_async) {
                    int pe = wait_rail_tx_idle(r);
                    if (pe < 0) return pe;
                }
                r->parent = c;
                r->rail_idx = ri;
                int rc = post_rail_range(c, r, slot, offset, offset + bytes, imm_data);
                return rc < 0 ? rc : (1 << ri);
            }
            uint32_t per_rail = (bytes + (uint32_t)nr - 1u) / (uint32_t)nr;
            per_rail = (per_rail + 63u) & ~63u;
            int mask = 0;
            for (int ri = 0; ri < nr; ri++) {
                uint32_t r_start = (uint32_t)ri * per_rail;
                if (r_start >= bytes) break;
                uint32_t r_end = r_start + per_rail;
                if (r_end > bytes) r_end = bytes;
                TorcRdmaRail *r = &c->rails[ri];
                if (r->tx_was_async) {
                    int pe = wait_rail_tx_idle(r);
                    if (pe < 0) return pe;
                }
                r->parent = c;
                r->rail_idx = ri;
                int rc = post_rail_range(c, r, slot, offset + r_start, offset + r_end, imm_data);
                if (rc < 0) return rc;
                mask |= (1 << ri);
            }
            return mask;
        }
        TorcRdmaRail *r = &c->rails[0];
        if (r->tx_was_async) {
            int pe = wait_rail_tx_idle(r);
            if (pe < 0) return pe;
        }
        r->parent = c;
        r->rail_idx = 0;
        int rc = post_rail_range(c, r, slot, offset, offset + bytes, imm_data);
        return rc < 0 ? rc : 1;
    }

    /* Async multi-rail striped path for large prefill buffers (> max_chunk) */
    uint32_t per_rail = (bytes + (uint32_t)nr - 1u) / (uint32_t)nr;
    per_rail = (per_rail + 63u) & ~63u;
    int mask = 0;

    for (int ri = 0; ri < nr; ri++) {
        uint32_t r_start = (uint32_t)ri * per_rail;
        if (r_start >= bytes) break;
        uint32_t r_end = r_start + per_rail;
        if (r_end > bytes) r_end = bytes;

        TorcRdmaRail *r = &c->rails[ri];
        if (ensure_rail_worker(c, ri) == 0) {
            pthread_mutex_lock(&r->tx_mu);
            while (r->tx_busy) {
                pthread_cond_wait(&r->tx_cv, &r->tx_mu);
            }
            int prev_err = r->tx_err;
            r->tx_err = 0;
            if (prev_err < 0) {
                pthread_mutex_unlock(&r->tx_mu);
                return prev_err;
            }
            r->tx_slot = slot;
            r->tx_start = offset + r_start;
            r->tx_end = offset + r_end;
            r->tx_imm = imm_data;
            r->tx_busy = 1;
            r->tx_was_async = 1;
            pthread_cond_signal(&r->tx_cv);
            pthread_mutex_unlock(&r->tx_mu);
        } else {
            r->parent = c;
            r->rail_idx = ri;
            int rc = post_rail_range(c, r, slot, offset + r_start, offset + r_end, imm_data);
            if (rc < 0) return rc;
        }
        mask |= (1 << ri);
    }
    return mask;
}

int torc_rdma_expected_mask(const TorcRdmaCtx *c, uint32_t rail_sel, uint32_t bytes) {
    if (!c || c->n_rails <= 0 || bytes > TORC_RDMA_SLOT_SIZE) return -1;
    int nr = c->n_rails;
    uint32_t chunk = c->max_chunk;
    if (bytes <= chunk) {
        if (c->decode_dual && nr > 1) {
            if (bytes < 8192u) {
                int ri = (int)(rail_sel % (uint32_t)nr);
                return 1 << ri;
            }
            uint32_t per_rail = (bytes + (uint32_t)nr - 1u) / (uint32_t)nr;
            per_rail = (per_rail + 63u) & ~63u;
            int mask = 0;
            for (int ri = 0; ri < nr; ri++) {
                if ((uint32_t)ri * per_rail >= bytes) break;
                mask |= (1 << ri);
            }
            return mask;
        }
        return 1;
    }
    uint32_t per_rail = (bytes + (uint32_t)nr - 1u) / (uint32_t)nr;
    per_rail = (per_rail + 63u) & ~63u;
    int mask = 0;
    for (int ri = 0; ri < nr; ri++) {
        if ((uint32_t)ri * per_rail >= bytes) break;
        mask |= (1 << ri);
    }
    return mask;
}

/* Dedicated 4-byte RDMA_WRITE_WITH_IMM to the reserved tail of slot 0 (offset SLOT_SIZE - 64)
 * for full-duplex stream credit ACKs without touching data bytes [0 .. SLOT_SIZE - 64). */
int torc_rdma_post_ack_imm(TorcRdmaCtx *c, uint32_t imm_data) {
    if (!c || c->n_rails <= 0) return -1;
    TorcRdmaRail *r = &c->rails[0];
    if (r->tx_was_async) {
        int pe = wait_rail_tx_idle(r);
        if (pe < 0) return pe;
    }
    r->parent = c;
    r->rail_idx = 0;
    uint32_t off = TORC_RDMA_SLOT_SIZE - 64u;
    return post_rail_range(c, r, 0, off, off + 4u, imm_data);
}

/* Non-blocking single-sweep poll across all rails' RCQs (touches only rcq + post_dummy_recv).
 * Returns 1 if a completion was popped (writing *out_rail and *out_imm), 0 if none ready, < 0 on error. */
int torc_rdma_poll_rcq_any(TorcRdmaCtx *c, int *out_rail, uint32_t *out_imm) {
    if (!c || c->n_rails <= 0) return -1;
    for (int ri = 0; ri < c->n_rails; ri++) {
        TorcRdmaRail *r = &c->rails[ri];
        struct ibv_wc rwc;
        int rn = ibv_poll_cq(r->rcq, 1, &rwc);
        if (rn < 0) return -41;
        if (rn == 1) {
            if (rwc.status != IBV_WC_SUCCESS) return -(int)rwc.status - 300;
            if (post_dummy_recv(r) != 0) return -42;
            *out_rail = ri;
            *out_imm = ntohl(rwc.imm_data);
            return 1;
        }
    }
    return 0;
}

/* Returns 1 if the companion TCP control fd has closed/errored, 0 if still open. */
int torc_rdma_tcp_dead(int tcp_fd) {
    if (tcp_fd < 0) return 0;
    struct pollfd pfd;
    pfd.fd = tcp_fd;
    pfd.events = POLLIN | POLLERR | POLLHUP;
    pfd.revents = 0;
    if (poll(&pfd, 1, 0) > 0) {
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return 1;
        if (pfd.revents & POLLIN) {
            char b;
            ssize_t r = recv(tcp_fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
            if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) return 1;
        }
    }
    return 0;
}

void torc_rdma_quiesce(TorcRdmaCtx *c) {
    if (!c) return;
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_ERR;
    for (int i = 0; i < c->n_rails; i++) {
        TorcRdmaRail *r = &c->rails[i];
        if (r->qp) {
            (void)ibv_modify_qp(r->qp, &attr, IBV_QP_STATE);
        }
    }
}

void torc_rdma_close(TorcRdmaCtx *c) {
    if (!c) return;
    torc_rdma_quiesce(c);
    for (int i = 0; i < c->n_rails; i++) {
        close_rail(&c->rails[i]);
    }
    free(c->tx_buf);
    free(c->rx_buf);
    free(c);
}
