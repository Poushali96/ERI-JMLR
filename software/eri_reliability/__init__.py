"""ERI research reference core, not a deployment certification system."""
from .core import (directional_distance, group_sum, admissibility, eri_index,
                   quadratic_components, corrected_distance, pooled_relative,
                   directional_interval, gram_alignment_bound, stage_alpha,
                   bennett_log_factor, sign_log_factor)
__all__ = ["directional_distance", "group_sum", "admissibility", "eri_index",
           "quadratic_components", "corrected_distance", "pooled_relative",
           "directional_interval", "gram_alignment_bound", "stage_alpha",
           "bennett_log_factor", "sign_log_factor"]
