class NoCamTargetLayerAndNotTraceableError(Exception):
    def __init__(self, *messages):
        self.messages = messages

    def __str__(self):
        return ' '.join(self.messages)


class ModelNotTraceableError(Exception):
    """An explainer that follows the traced graph of a model was given a model
    that ``torch.fx`` cannot trace.
    """

    def __init__(self, explainer: str, cause: Exception):
        super().__init__(explainer, cause)
        self.explainer = explainer
        self.cause = cause

    def __str__(self):
        return (
            f"{self.explainer} propagates relevance along the graph that torch.fx traces "
            f"of a model, and this model cannot be traced ({type(self.cause).__name__}: "
            f"{self.cause})."
        )
