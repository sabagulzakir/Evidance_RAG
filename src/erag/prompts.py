"""All prompts. Systems B, C and D use the SAME answer prompt, so differences between them
come only from evidence grading, re-search and abstention."""

SYSTEM = ("You are a careful assistant answering medical exam questions for a research study. "
          "This is a research prototype, not medical advice.")


def fmt_options(options):
    return "\n".join(f"{k}. {v}" for k, v in options.items())


def fmt_evidence(passages):
    return "\n\n".join(f"[{i + 1}] ({p['title']}) {p['content']}" for i, p in enumerate(passages))


def closed_book(question, options):
    return (f"Answer the multiple-choice medical question.\n\n"
            f"Question: {question}\n\nOptions:\n{fmt_options(options)}\n\n"
            "Reply in exactly this format:\n"
            "Answer: <one letter>\n"
            "Reason: <one short sentence>")


def with_evidence(question, options, passages):
    return (f"Answer the multiple-choice medical question using the evidence passages.\n\n"
            f"Evidence:\n{fmt_evidence(passages)}\n\n"
            f"Question: {question}\n\nOptions:\n{fmt_options(options)}\n\n"
            "Reply in exactly this format:\n"
            "Answer: <one letter>\n"
            "Citations: <numbers of the passages that support the answer, e.g. [1][3], or [] if none>\n"
            "Reason: <one short sentence>")


def grade(question, options, passages):
    return (f"Evidence:\n{fmt_evidence(passages)}\n\n"
            f"Question: {question}\n\nOptions:\n{fmt_options(options)}\n\n"
            "Do the evidence passages contain enough information to determine the correct "
            "option with confidence? Answer only Yes or No.")


def rewrite(question):
    # Options are deliberately NOT shown: retrieval must use the question only.
    return ("Rewrite the following medical question as a short search query (at most 20 words) "
            "of the key medical concepts needed to answer it. Output only the query.\n\n"
            f"Question: {question}")
