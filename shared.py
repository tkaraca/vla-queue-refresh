"""One observation encoding shared by the unchanged X-VLA action sampler."""
class SharedEncoding:
    def __init__(self, model):
        self.model = model
        self.calls = 0
        self.encoded_rows = 0

    def __getattr__(self, key):
        return getattr(self.model, key)

    def forward_vlm(self, input_ids, pixel_values, image_mask):
        if pixel_values.shape[0] != 1 or image_mask.shape[0] != 1:
            raise ValueError("Expected a single RGB observation")
        self.calls += 1
        self.encoded_rows += pixel_values.shape[0]
        features = self.model.forward_vlm(input_ids[:1], pixel_values, image_mask)
        if set(features) != {"vlm_features", "aux_visual_inputs"}:
            raise ValueError("Unexpected X-VLA output schema")
        return {key: value.expand(input_ids.shape[0], -1, -1) for key, value in features.items()}

    def generate(self, inputs, steps, count=20):
        """Use the pinned model's original sampling, noise and denoising code."""
        if any(v.shape[0] != 1 for v in inputs.values()) or count < 1:
            raise ValueError("One observation per call required")
        batch = dict(inputs)
        for key in ("input_ids", "domain_id", "proprio"):
            t = batch[key]
            batch[key] = t.expand(count, *t.shape[1:])
        before = self.calls
        result = type(self.model).generate_actions(self, **batch, steps=steps)
        if self.calls != before + 1 or result.shape[0] != count:
            raise ValueError("Unexpected encoder use or sample count")
        return result