import numpy as np
from scipy.linalg import cho_factor, cho_solve

from pack_qwen4_w3_experts import E4M3, HIDDEN, INTERMEDIATE
from qwen4_gptq.quantize import Encoder, energy, expert_metrics, gated_hidden, grouped_bits, inverse_factor
from qwen4_gptq.v3 import pack_bank


class DownRefitEncoder(Encoder):
    def expert(self, i, inputs):
        banks, gu_words, down_words, fit, heldout, _, damp, prior_rows = inputs
        split = int(banks.splits[i, 2])
        scales = banks.scales[i]
        blobs, baseline, teacher_gu, teacher_down, confidence = self.expert_weights(i, banks, gu_words, down_words)
        fit_x, fit_routes, _ = fit
        tokens, route = fit_routes[i]
        gate, up, down = baseline
        candidate_down = down
        if len(tokens):
            x = fit_x[tokens]
            hidden = self.rotate(gated_hidden(x @ np.concatenate((gate, up)).T), 64)
            target = self.rotate(gated_hidden(x @ teacher_gu.T), 64) @ teacher_down.T
            residual = target - hidden @ down.T
            weighted_x = hidden * route[:, None]
            weighted_error = residual * route[:, None]
            hessian = weighted_x.T @ weighted_x
            squared = np.square(route)
            effective = float(squared.sum()) ** 2 / max(float(squared @ squared), 1e-20)
            damping = damp + prior_rows / (4 * max(effective, 1))
            hessian.flat[::INTERMEDIATE + 1] += max(damping * np.trace(hessian) / INTERMEDIATE, 1e-9)
            factor = cho_factor(hessian, lower=True, check_finite=False)
            update = cho_solve(factor, weighted_x.T @ weighted_error, check_finite=False)
            proposal = down + update.T
            inverse = inverse_factor(hidden, route, None, damp, prior_rows / 4)
            bits = grouped_bits(split, HIDDEN, INTERMEDIATE, True)
            scale_table = np.broadcast_to(E4M3[None, :127] * scales[2], (HIDDEN, 127)).copy()
            fitted, codes, flags = self.quantize(proposal, bits, inverse, scale_table)
            fitted_error = weighted_error - weighted_x @ (fitted - down).T
            if energy(fitted_error) < energy(weighted_error):
                candidate_down = fitted
                blobs = (*blobs[:2], pack_bank(codes, flags, split, True))

        teacher = (*np.split(teacher_gu, 2, axis=0), teacher_down)
        metrics, held_tokens, held_output = expert_metrics(self, baseline, (gate, up, candidate_down), teacher, heldout, i)
        return scales, blobs, metrics, confidence, len(tokens), held_tokens, held_output
