from langchain_core.messages import AIMessage

from agents.router import finalize, route, rule_based_plan, update_memory, Plan


class FakeLLM:
    def __init__(self, content=None, error=None):
        self.content, self.error = content, error

    def invoke(self, messages):
        if self.error:
            raise self.error
        return AIMessage(self.content)


def test_rules_weather_with_location_and_day():
    plan = rule_based_plan("Will it rain tomorrow in London?", {})
    assert plan.intents == ["weather"]
    assert plan.location == "London"
    assert plan.when == "tomorrow"
    assert plan.forecast_days == 3


def test_rules_news_topic_and_both_intents():
    plan = rule_based_plan("Any news about electric cars?", {})
    assert plan.intents == ["news"] and plan.news_topic == "electric cars"
    both = rule_based_plan("What's the weather in Rome and the latest news?", {})
    assert set(both.intents) == {"weather", "news"} and both.location == "Rome"


def test_rules_follow_up_reuses_previous_intent():
    memory = {"last_intents": ["weather"], "last_location": "Almaty"}
    plan = finalize(rule_based_plan("What about Paris?", memory), memory)
    assert plan.intents == ["weather"] and plan.location == "Paris"
    tomorrow = finalize(rule_based_plan("and tomorrow?", memory), memory)
    assert tomorrow.intents == ["weather"] and tomorrow.location == "Almaty" and tomorrow.when == "tomorrow"


def test_missing_location_asks_for_clarification():
    plan = finalize(Plan(intents=["weather"]), {})
    assert plan.clarification and "city" in plan.clarification.lower()


def test_category_words_become_headline_feeds():
    plan = finalize(Plan(intents=["news"], news_topic="tech news"), {})
    assert plan.news_topic is None and plan.news_category == "technology"


def test_llm_router_json_is_used():
    llm = FakeLLM('{"intents": ["weather"], "location": "Oslo", "when": "week", "news_topic": null}')
    plan, error = route(llm, "weather in Oslo this week", [], {})
    assert error is None and plan.method == "llm"
    assert plan.location == "Oslo" and plan.forecast_days == 7


def test_llm_failure_falls_back_to_rules():
    plan, error = route(FakeLLM(error=ConnectionError("ollama down")), "weather in Berlin", [], {})
    assert plan.method == "rules" and plan.location == "Berlin"
    assert "ollama down" in error


def test_invalid_llm_json_falls_back_to_rules():
    plan, error = route(FakeLLM("sorry, I cannot do JSON"), "latest headlines", [], {})
    assert plan.method == "rules" and plan.intents == ["news"] and error


def test_memory_is_updated():
    memory = update_memory({}, Plan(intents=["weather"], location="Rome", when="tomorrow"))
    assert memory == {"last_intents": ["weather"], "last_location": "Rome", "last_when": "tomorrow"}
