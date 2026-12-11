use ion_model::{Dtype, MixerSpec, Model, ModelConfig};

use super::hyperconn::load_gated_mixer;
use super::layer::load_layer_at_prefix;
use super::linear::upload_linear;
use super::tensor::{upload_bf16_plus_one, upload_raw};
use super::{MtpWeights, OfficialMtpWeights, WeightArenas, find_first_tensor};

use crate::error::Result;
use crate::plan::Pool;

pub(super) fn load_mtp_weights(
    model: &Model,
    prefix: &str,
    config: &ModelConfig,
    arenas: &mut WeightArenas,
    pool: Pool,
) -> Result<Option<MtpWeights>> {
    let h = config.hidden_size as usize;
    let b = config.hyper_branches as usize;
    let r = config.hyper_rank as usize;
    // Official HuggingFace Qwen4 MTP layout (F20).
    let off_emb = find_first_tensor(
        model,
        &[
            "mtp.pre_fc_norm_embedding.weight".to_owned(),
            format!("{prefix}mtp.pre_fc_norm_embedding.weight"),
        ],
    );
    if let Some(emb_name) = off_emb {
        let mtp_prefix = emb_name
            .strip_suffix("pre_fc_norm_embedding.weight")
            .unwrap_or("mtp.");
        let pre_fc_norm_embedding =
            upload_bf16_plus_one(model, arenas, pool, &emb_name, &[h as u64])?;
        let pre_fc_norm_hidden = upload_bf16_plus_one(
            model,
            arenas,
            pool,
            &format!("{mtp_prefix}pre_fc_norm_hidden.weight"),
            &[(b * h) as u64],
        )?;
        let fc_embedding = upload_linear(
            model,
            arenas,
            pool,
            &format!("{mtp_prefix}fc_embedding.weight"),
            h,
            h,
        )?
        .0;
        let fc_hidden = upload_linear(
            model,
            arenas,
            pool,
            &format!("{mtp_prefix}fc_hidden.weight"),
            h,
            h,
        )?
        .0;
        // Official MTP layer 0 is a QSA + MoE decoder layer; take specs from the model's QSA layer.
        let qsa_spec = config
            .layers
            .iter()
            .find(|l| matches!(l.mixer, MixerSpec::SparseAttention { .. }))
            .or_else(|| config.layers.last())
            .expect("model has at least one layer")
            .clone();
        let (layer, _, _, _) = load_layer_at_prefix(
            model,
            &format!("{mtp_prefix}layers.0"),
            config,
            arenas,
            None,
            &qsa_spec,
            pool,
            false,
        )?;
        let mixer = load_gated_mixer(
            model,
            arenas,
            pool,
            &format!("{mtp_prefix}hyper_connection_mixer"),
            h,
            b,
            r,
        )?;
        return Ok(Some(MtpWeights::Official(Box::new(OfficialMtpWeights {
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            layer,
            layer_spec: qsa_spec,
            mixer,
        }))));
    }

    let enorm_name = find_first_tensor(
        model,
        &[
            "mtp.enorm.weight".to_owned(),
            format!("{prefix}mtp.enorm.weight"),
            "mtp.embed_norm.weight".to_owned(),
            format!("{prefix}mtp.embed_norm.weight"),
        ],
    );
    let hnorm_name = find_first_tensor(
        model,
        &[
            "mtp.hnorm.weight".to_owned(),
            format!("{prefix}mtp.hnorm.weight"),
            "mtp.hidden_norm.weight".to_owned(),
            format!("{prefix}mtp.hidden_norm.weight"),
        ],
    );
    let eh_proj_name = find_first_tensor(
        model,
        &[
            "mtp.eh_proj.weight".to_owned(),
            format!("{prefix}mtp.eh_proj.weight"),
            "mtp.fc.weight".to_owned(),
            format!("{prefix}mtp.fc.weight"),
        ],
    );
    let head_norm_name = find_first_tensor(
        model,
        &[
            "mtp.shared_head.norm.weight".to_owned(),
            format!("{prefix}mtp.shared_head.norm.weight"),
            "mtp.norm.weight".to_owned(),
            format!("{prefix}mtp.norm.weight"),
        ],
    );
    let (Some(enorm), Some(hnorm), Some(eh_proj), Some(head_norm)) =
        (enorm_name, hnorm_name, eh_proj_name, head_norm_name)
    else {
        return Ok(None);
    };

    let embed_norm = upload_raw(
        model,
        arenas,
        pool,
        &enorm,
        Dtype::Bf16,
        &[u64::from(config.hidden_size)],
    )?;
    let hidden_norm = upload_raw(
        model,
        arenas,
        pool,
        &hnorm,
        Dtype::Bf16,
        &[u64::from(config.hidden_size)],
    )?;
    let eh_proj = upload_linear(model, arenas, pool, &eh_proj, h, 2 * h)?.0;
    let head_norm = upload_raw(
        model,
        arenas,
        pool,
        &head_norm,
        Dtype::Bf16,
        &[u64::from(config.hidden_size)],
    )?;
    Ok(Some(MtpWeights::Legacy {
        embed_norm,
        hidden_norm,
        eh_proj,
        head_norm,
    }))
}
