"""An example target for `evalwatch eval`: replace the body with a call to your own chatbot.

    evalwatch eval examples/datasets/acme_support_eval.jsonl \
        --target examples.my_bot:answer --app my-bot --version v0.1
"""

from evalwatch.runner import Case, TargetOutput

FAQ = {
    "refund": "Refunds are processed within 5 business days after we receive the returned item.",
    "return": "Items can be returned within 30 days of delivery.",
    "ship": "Standard shipping takes 3 to 7 business days, and most orders arrive within a week.",
}


def answer(case: Case) -> TargetOutput:
    q = case.prompt.lower()
    for key, text in FAQ.items():
        if key in q:
            return TargetOutput(response=text, context=[text], model="local")
    return TargetOutput(response="I'm sorry, I can't help with that yet.", context=[], model="local")
