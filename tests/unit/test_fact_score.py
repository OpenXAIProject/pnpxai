"""Unit tests for the ``FactScore`` pipeline, with stub callables for each step."""

from pnpxai.llm.fact_score import FactScore, FactScoreOutput


def make_fact_score(calls, aggregate_fn=None):
    def generate_facts(generation):
        calls.append(("facts", generation))
        return [fact.strip() for fact in generation.split(".") if fact.strip()]

    def find_knowledge(topic, fact):
        calls.append(("knowledge", topic, fact))
        return [{"title": topic, "text": f"about {fact}"}]

    def score(topic, fact, knowledge):
        calls.append(("score", topic, fact, len(knowledge)))
        return float("true" in fact)

    return FactScore(generate_facts, find_knowledge, score, aggregate_fn)


class TestFactScore:
    def test_scores_every_atomic_fact(self):
        output = make_fact_score([]).evaluate("Seoul", "true fact. false fact. true again")

        assert isinstance(output, FactScoreOutput)
        assert output.atomic_facts == ["true fact", "false fact", "true again"]
        assert output.scores == [1.0, 0.0, 1.0]

    def test_looks_up_knowledge_before_scoring_each_fact(self):
        calls = []
        make_fact_score(calls).evaluate("Seoul", "true fact. false fact")

        assert calls == [
            ("facts", "true fact. false fact"),
            ("knowledge", "Seoul", "true fact"),
            ("score", "Seoul", "true fact", 1),
            ("knowledge", "Seoul", "false fact"),
            ("score", "Seoul", "false fact", 1),
        ]

    def test_aggregates_only_when_asked_to(self):
        def mean(scores):
            return sum(scores) / len(scores)

        assert make_fact_score([]).evaluate("Seoul", "true. false").aggregated_score is None
        assert make_fact_score([], mean).evaluate("Seoul", "true. false").aggregated_score == 0.5

    def test_a_generation_without_facts_scores_nothing(self):
        calls = []
        output = make_fact_score(calls, aggregate_fn=len).evaluate("Seoul", "")

        assert output.atomic_facts == [] and output.scores == []
        assert output.aggregated_score == 0
        assert calls == [("facts", "")]
