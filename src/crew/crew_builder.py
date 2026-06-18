from crewai import Crew, Process
from src.crew.agents import build_agents
from src.crew.tasks import build_tasks


def run_crew(model: str, question: str, context: str, mcp_context: str):
    research_agent, response_agent, evaluation_agent = build_agents(model)
    research_task, response_task, evaluation_task = build_tasks(
        research_agent, response_agent, evaluation_agent
    )

    crew = Crew(
        agents=[research_agent, response_agent, evaluation_agent],
        tasks=[research_task, response_task, evaluation_task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff(
        inputs={
            "question": question,
            "context": context,
            "mcp_context": mcp_context,
        }
    )
    return result
