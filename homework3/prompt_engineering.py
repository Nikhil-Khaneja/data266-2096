import json
import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv("homework3/.env")

PROBLEM_A = (
    "A bakery bakes 144 cupcakes. They are packed into boxes of 12. The bakery sells "
    "3 boxes in the morning and 4 boxes in the afternoon, at $15 per box. How much "
    "money did the bakery make by the end of the day?"
)
PROBLEM_B = (
    "Amy, Ben, and Cara each own a different pet: a cat, a dog, and a fish. "
    "Amy does not own the cat. Ben does not own the dog or the fish. "
    "Who owns which pet?"
)

parser = StrOutputParser()


def make_llm(temperature=0.0):
    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    return ChatOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        model=model_name,
        temperature=temperature,
    )


def zero_shot(llm, problem):
    prompt = ChatPromptTemplate.from_template("{problem}")
    chain = prompt | llm | parser
    return chain.invoke({"problem": problem})


FEW_SHOT_A = PromptTemplate.from_template(
    "Q: A shop has 8 chairs and sells 3. How many chairs are left?\nA: 5\n\n"
    "Q: A basket has 10 apples and 4 are eaten. How many apples remain?\nA: 6\n\n"
    "Q: {problem}\nA:"
)
FEW_SHOT_B = PromptTemplate.from_template(
    "Q: Tom and Jerry each own a different pet, a bird or a snake. Tom does not "
    "own the snake. Who owns which pet?\nA: Tom owns the bird, Jerry owns the snake.\n\n"
    "Q: Sam and Lee each drive a different car color, red or blue. Sam does not "
    "drive red. Who drives which color?\nA: Sam drives blue, Lee drives red.\n\n"
    "Q: {problem}\nA:"
)


def few_shot(llm, problem, template):
    chain = template | llm | parser
    return chain.invoke({"problem": problem})


COT_A = PromptTemplate.from_template(
    "Q: A store has 20 shirts. It packs them into bags of 5. It sells 2 bags at "
    "$10 per bag. How much money did the store make?\n"
    "A: Let's think step by step. 20 shirts packed into bags of 5 gives 20 / 5 = 4 bags. "
    "It sells 2 bags at $10 each, so revenue = 2 * $10 = $20. Final answer: $20.\n\n"
    "Q: {problem}\nA: Let's think step by step."
)
COT_B = PromptTemplate.from_template(
    "Q: Two friends, Max and Ivy, each own a different instrument: a guitar or a "
    "drum. Max does not own the drum. Who owns which instrument?\n"
    "A: Let's think step by step. There are two instruments and two people. Max does "
    "not own the drum, so Max must own the guitar. That leaves the drum for Ivy. "
    "Final answer: Max owns the guitar, Ivy owns the drum.\n\n"
    "Q: {problem}\nA: Let's think step by step."
)


def chain_of_thought(llm, problem, template):
    chain = template | llm | parser
    return chain.invoke({"problem": problem})


def zero_shot_cot(llm, problem):
    prompt = ChatPromptTemplate.from_template("{problem}\n\nLet's think step by step.")
    chain = prompt | llm | parser
    return chain.invoke({"problem": problem})


META_TEMPLATE = ChatPromptTemplate.from_template(
    "You are an expert problem solver. For the problem below, follow this exact "
    "procedure and label each part of your response:\n"
    "1) PROBLEM TYPE: name the category of problem this is.\n"
    "2) STRATEGY: state, in one sentence, the general strategy for solving that "
    "category of problem.\n"
    "3) SOLUTION: apply the strategy to this specific problem.\n"
    "4) VERIFY: sanity-check the solution in one sentence.\n"
    "5) FINAL ANSWER: state the final answer alone.\n\n"
    "Problem: {problem}"
)


def meta_prompt(llm, problem):
    chain = META_TEMPLATE | llm | parser
    return chain.invoke({"problem": problem})


BRANCH_TEMPLATE = ChatPromptTemplate.from_template(
    "Problem: {problem}\n\n"
    "Propose {n} different, distinctly-approached ways to solve this problem. "
    "For each, write only 2-3 sentences of reasoning and end with 'Answer: <value>'. "
    "Label them Thought 1, Thought 2, Thought 3."
)
EVAL_TEMPLATE = ChatPromptTemplate.from_template(
    "Problem: {problem}\n\nHere are three candidate solutions:\n{thoughts}\n\n"
    "Evaluate each thought for correctness in one short sentence, then state which "
    "single thought number is most likely correct and why."
)
FINAL_TEMPLATE = ChatPromptTemplate.from_template(
    "Problem: {problem}\n\nCandidate solutions:\n{thoughts}\n\nEvaluation:\n{evaluation}\n\n"
    "Using the evaluation above, give the single best final answer only, with no "
    "extra explanation."
)


def tree_of_thoughts(llm_generate, llm_eval, problem, n=3):
    branches = (BRANCH_TEMPLATE | llm_generate | parser).invoke(
        {"problem": problem, "n": n}
    )
    evaluation = (EVAL_TEMPLATE | llm_eval | parser).invoke(
        {"problem": problem, "thoughts": branches}
    )
    final = (FINAL_TEMPLATE | llm_eval | parser).invoke(
        {"problem": problem, "thoughts": branches, "evaluation": evaluation}
    )
    return {"branches": branches, "evaluation": evaluation, "final": final}


def run_all():
    llm = make_llm(temperature=0.0)
    llm_creative = make_llm(temperature=0.8)

    results = {}

    results["zero_shot"] = {
        "A": zero_shot(llm, PROBLEM_A),
        "B": zero_shot(llm, PROBLEM_B),
    }
    results["few_shot"] = {
        "A": few_shot(llm, PROBLEM_A, FEW_SHOT_A),
        "B": few_shot(llm, PROBLEM_B, FEW_SHOT_B),
    }
    results["chain_of_thought"] = {
        "A": chain_of_thought(llm, PROBLEM_A, COT_A),
        "B": chain_of_thought(llm, PROBLEM_B, COT_B),
    }
    results["zero_shot_cot"] = {
        "A": zero_shot_cot(llm, PROBLEM_A),
        "B": zero_shot_cot(llm, PROBLEM_B),
    }
    results["meta_prompting"] = {
        "A": meta_prompt(llm, PROBLEM_A),
        "B": meta_prompt(llm, PROBLEM_B),
    }
    results["tree_of_thoughts"] = {
        "A": tree_of_thoughts(llm_creative, llm, PROBLEM_A),
        "B": tree_of_thoughts(llm_creative, llm, PROBLEM_B),
    }
    return results


if __name__ == "__main__":
    out = run_all()
    os.makedirs("homework3/data", exist_ok=True)
    with open("homework3/data/prompt_engineering_results.json", "w") as f:
        json.dump(out, f, indent=2)
    for technique, tracks in out.items():
        print(f"\n===== {technique} =====")
        for track, answer in tracks.items():
            print(f"--- track {track} ---")
            print(answer)
