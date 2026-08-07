"""Send live traffic from your chatbot to evalwatch with the SDK.

Start the server first (`evalwatch serve`), then run: python examples/sdk_example.py
"""

from evalwatch.sdk import EvalWatch

ew = EvalWatch("http://127.0.0.1:8000", app="sdk-demo", version="v0.1")

KB = ["Refunds are processed within 5 business days after we receive the returned item."]


@ew.trace(model="small-chat")
def answer(question: str) -> dict:
    # call your model here; return the text plus anything you know about the call
    return {"response": KB[0], "context": KB, "input_tokens": 120, "output_tokens": 18}


if __name__ == "__main__":
    for q in ["How long do refunds take?", "When will I get my money back?"]:
        print(answer(q)["response"])
    ew.flush()
    print(f"sent={ew.sent} failed={ew.failed} dropped={ew.dropped}")
