use std::sync::Arc;
use std::time::Instant;

use gpui::Context;

use super::{BgUpdate, IonStudioApp};
use crate::client::JobProgressUpdate;
use crate::monitor::MonitorEvent;

impl IonStudioApp {
    pub(super) fn spawn_refresh(&mut self) {
        if self.refresh_in_flight || self.switching {
            return;
        }
        self.refresh_in_flight = true;
        let generation = self.sync_generation;
        let client = self.client.clone();
        let inbox = Arc::clone(&self.inbox);
        std::thread::spawn(move || {
            let msg = match (client.list_models(), client.status()) {
                (Ok(models), Ok(status)) => BgUpdate::Refreshed {
                    generation,
                    models,
                    status,
                },
                (Err(e), _) | (_, Err(e)) => BgUpdate::RefreshFailed {
                    generation,
                    msg: e.to_string(),
                },
            };
            inbox.lock().unwrap().push(msg);
        });
    }

    pub(super) fn load_selected_now(&mut self, cx: &mut Context<Self>) {
        self.show_model_menu = false;
        if self.running
            || self.switching
            || self.selected_model_id.is_empty()
            || (self.is_selected_loaded() && !self.text_engine_dirty())
        {
            cx.notify();
            return;
        }
        let model_id = self.selected_model_id.clone();
        let runtime_cfg = self.text_runtime_config();
        self.sync_generation = self.sync_generation.wrapping_add(1);
        let generation = self.sync_generation;
        self.switching = true;
        self.running = true;
        self.run_kind = self.selected_kind;
        self.run_started_at = Some(Instant::now());
        self.run_dims_label = model_id.clone();
        self.live_preview = None;
        self.error_banner = None;
        self.progress = Some(JobProgressUpdate {
            stage: "switching".to_owned(),
            step: 0,
            total_steps: 1,
            vram_mib: self.status.vram_used_bytes / (1024 * 1024),
            vram_total_mib: self.status.vram_total_bytes / (1024 * 1024),
            elapsed_ms: 0,
            message: format!("Loading {model_id}"),
            preview_png: None,
        });
        cx.notify();

        let client = self.client.clone();
        let inbox = Arc::clone(&self.inbox);
        std::thread::spawn(move || {
            let msg = match client.select_model(&model_id, runtime_cfg) {
                Ok(status) => BgUpdate::ResidencyChanged {
                    generation,
                    status,
                    note: format!("Loaded {model_id}"),
                },
                Err(e) => BgUpdate::JobError(format!("Model load failed: {e}")),
            };
            inbox.lock().unwrap().push(msg);
        });
    }

    pub(super) fn unload_gpu_model(&mut self, cx: &mut Context<Self>) {
        self.show_model_menu = false;
        if self.running || self.switching || self.status.model_id.is_empty() {
            cx.notify();
            return;
        }
        self.sync_generation = self.sync_generation.wrapping_add(1);
        let generation = self.sync_generation;
        self.switching = true;
        self.running = true;
        self.run_started_at = Some(Instant::now());
        self.run_kind = self.status.model_kind.unwrap_or(self.selected_kind);
        self.run_dims_label.clear();
        self.error_banner = None;
        self.progress = Some(JobProgressUpdate {
            stage: "switching".to_owned(),
            step: 0,
            total_steps: 1,
            vram_mib: self.status.vram_used_bytes / (1024 * 1024),
            vram_total_mib: self.status.vram_total_bytes / (1024 * 1024),
            elapsed_ms: 0,
            message: "Unloading model".to_owned(),
            preview_png: None,
        });
        cx.notify();

        let client = self.client.clone();
        let inbox = Arc::clone(&self.inbox);
        std::thread::spawn(move || {
            let msg = match client.unload_model() {
                Ok(status) => BgUpdate::ResidencyChanged {
                    generation,
                    status,
                    note: "Model unloaded".to_owned(),
                },
                Err(e) => BgUpdate::JobError(format!("Unload failed: {e}")),
            };
            inbox.lock().unwrap().push(msg);
        });
    }

    pub(super) fn on_monitor_event(&mut self, event: &MonitorEvent, cx: &mut Context<Self>) {
        let MonitorEvent::LoadModel(model_id) = event else {
            self.unload_gpu_model(cx);
            return;
        };
        self.select_model_ui(model_id.clone(), cx);
        if self.selected_model_id == *model_id {
            self.load_selected_now(cx);
        }
    }
}
