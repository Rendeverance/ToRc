//! qwen - the Qwen family and the relatives that share its forward pass (ERNIE 4.5, GLM-4.7-Flash, Moonlight, LFM2):
//! the hyperparameters (hparams.rs), the forward pass (forward.rs), Flash Next's hyper-connections (hc.rs), the MTP
//! blocks that draft for them (mtp.rs; mtp_hc.rs for Flash Next), Qwen4 whole on the NPU (npu_hc.rs), what a picture
//! changes in Flash Next's and Qwen4's pass (picture.rs), and the chat side: the server half (serve.rs), which
//! serves the relatives too, each in its own chat format (models/ernie, glm, moonlight, lfm2), and the Qwen models' own
//! format (chat.rs). sample.rs picks each token, greedy or sampled.

pub mod chat;
pub mod dflash;
pub mod forward;
pub mod hc;
pub mod hparams;
pub mod mtp;
pub mod mtp_hc;
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), any(windows, target_os = "linux")))]
pub mod npu_hc;
#[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), any(windows, target_os = "linux"))))]
#[path = "npu_hc_none.rs"]
pub mod npu_hc;
pub mod picture;
pub mod sample;
pub mod serve;
pub mod slots;
