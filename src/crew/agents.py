from crewai import Agent, LLM
from src.config import CONFIG


def build_agents(model: str):
    llm = LLM(
        model=model,
        base_url=CONFIG.ollama_base_url,
        api_key=CONFIG.ollama_api_key,
        temperature=0,
    )

    research_agent = Agent(
        role="Research Agent",
        goal="Retrieve accurate enterprise context and summarize relevant evidence.",
        backstory="Specialist in searching enterprise knowledge sources and extracting relevant facts.",
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    response_agent = Agent(
        role="Response Generation Agent",
        goal="Generate a clear, grounded response using only retrieved context.",
        backstory="Expert technical writer focused on correctness and traceability.",
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    evaluation_agent = Agent(
        role="Evaluation Agent",
        goal="Assess answer quality and identify faithfulness or relevance risks.",
        backstory="Quality analyst for retrieval-augmented systems and response reliability.",
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    return research_agent, response_agent, evaluation_agent
