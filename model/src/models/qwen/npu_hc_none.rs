//! npu_hc_none.rs - npu_hc.rs where no NPU backend is built (macOS): economy mode is refused, and nothing else changes.

use crate::hparams::Hparams;
use crate::weights::Weights;
use format::{Result, err};

pub fn choose(_n_layer: usize) -> Result<()> {
    if crate::switches::on("TORC_ECONOMY") {
        return err("TORC_ECONOMY: this build has no NPU backend");
    }
    Ok(())
}

pub fn held() -> Option<(usize, usize)> {
    None
}

pub fn holds(_l: usize) -> bool {
    false
}

/// Never made here.
pub struct HcNpu {
    pub l0: usize,
    pub l1: usize,
    pub ple_rows: Vec<f32>,
    none: std::convert::Infallible,
}

impl HcNpu {
    pub fn load(_: &Weights, _: &Hparams, _: usize, _: (usize, usize), _: Option<usize>) -> Result<HcNpu> {
        err("economy mode: this build has no NPU backend")
    }
    pub fn spec_begin(&mut self) {
        match self.none {}
    }
    pub fn spec_end(&mut self, _keep: bool) {
        match self.none {}
    }
    pub fn has_head(&self) -> bool {
        match self.none {}
    }
    pub fn ple_layer(&self) -> Option<usize> {
        match self.none {}
    }
    pub fn state(&self) -> Vec<f32> {
        match self.none {}
    }
    pub fn set_state(&mut self, _: &[f32]) {
        match self.none {}
    }
    pub fn run(
        &mut self,
        _: usize,
        _: usize,
        _: &mut [f32],
        _: &mut [f32],
        _: usize,
        _: &mut dyn FnMut(usize, &mut [f32], usize) -> Result<()>,
    ) -> Result<()> {
        match self.none {}
    }
}
