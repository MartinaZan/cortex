from src.evaluation.evaluation_metric_base import EvaluationMetric
from src.core.oracle_base import Oracle
from src.core.explainer_base import Explainer
import torch

class FidelityProbaMetric(EvaluationMetric):
    """
    Fidelity_proba is the variant of the fidelity metric that considers the raw oracle's output
    probabilities instead of the indicator function.
    """

    def __init__(self, config_dict=None) -> None:
        super().__init__(config_dict)
        self._name = 'Fidelity_proba'

    def evaluate(self, instance_1 , instance_2 , oracle : Oracle=None, explainer : Explainer=None, dataset = None):

        # Get oracle probability for the original instance
        logits_G = oracle.predict_proba(instance_1)
        probs_G = torch.softmax(logits_G, dim=0)
        f_G = probs_G[instance_1.label].item()

        # Get oracle probability for the counterfactual instance
        logits_G_prime = oracle.predict_proba(instance_2)
        probs_G_prime = torch.softmax(logits_G_prime, dim=0)
        f_G_prime = probs_G_prime[instance_1.label].item()

        # Decrement call counter
        oracle._call_counter -= 2

        # Fidelity difference
        result = f_G - f_G_prime
        
        return result