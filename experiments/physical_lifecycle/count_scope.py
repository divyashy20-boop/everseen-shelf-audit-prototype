"""Explicit expected-SKU count projection for known non-target boundary boxes.

Preserve every unknown, weak, expected-SKU and capture-boundary-uncertain box.
Only a confident, enrolled, allowed, non-expected SKU crossing the artificial
zone boundary is excluded from this count subaudit. All detector outputs remain
saved. This projection cannot certify complete occupancy or disorder metrics.
"""
from .registered import RegisteredPipeline


class SKUScopedRegisteredPipeline(RegisteredPipeline):
    def __init__(self, base, registry, expected, allowed):
        super().__init__(base, registry)
        self.expected, self.allowed = set(expected), set(allowed)

    def predict_request(self, request):
        result = super().predict_request(request)
        all_predictions = result['predictions']
        selected, excluded = [], []
        for prediction in all_predictions:
            if (prediction.get('zone_reason') in ('partial_zone_coverage','ambiguous_zone')
                    and prediction.get('sku') in self.allowed-self.expected
                    and prediction['confidence'] >= .5
                    and not prediction.get('inference_geometry',{}).get('boundary_uncertain')):
                excluded.append(dict(prediction, exclusion_reason='confident_known_nonexpected_sku_at_artificial_zone_boundary'))
            else:
                selected.append(prediction)
        result.update(predictions=selected, all_registered_predictions=all_predictions,
                      known_nonexpected_boundary_exclusions=excluded,
                      audit_measurement_scope='Expected-SKU inventory count only; no complete zone occupancy/disorder claim.')
        return result
