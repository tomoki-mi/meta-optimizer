import os
import re
import json
from typing import TypedDict, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from meta_optimizer.registry.registry import FUNCTIONS_DIR

# --- Agent State Definition ---
class AgentState(TypedDict):
    """Represents the state of our agent's workflow."""
    property_name: str
    analysis: dict
    generated_code: str
    error: str | None

# --- Prompt Templates ---
ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in scientific computing and material science. Your task is to analyze search results about a physical property and extract the key information needed to create a simulation function for it."),
    ("human", """
    Please perform a web search to find information about the physical property '{property_name}'.
    Based on your search, please extract the following information:
    1.  **function_name**: A concise, valid Python function name (snake_case) representing the primary calculation method found.
    2.  **description**: A brief, one-sentence description of what this calculation method does.
    3.  **parameters**: A list of essential input parameters for this calculation. For each parameter, provide:
        -   `name`: A valid Python variable name (snake_case).
        -   `label`: A human-readable label for the UI (e.g., 'Temperature').
        -   `type`: The data type ('float' or 'int').
        -   `min`, `max`: Plausible minimum and maximum values for a search range.

    Please provide the output in a structured JSON format.

    JSON OUTPUT:
    """),
])

CODE_GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are an expert Python programmer. Your task is to generate a Python script containing a dummy function and its metadata dictionary based on the provided analysis. The function should accept the specified parameters and return a placeholder value of 0.0."),
    ("human", """
    Based on the following analysis, please generate a complete Python script.

    ANALYSIS:
    ---
    Function Name: {function_name}
    Description: {description}
    Parameters: {parameters}
    ---

    The script must contain:
    1.  A Python function named `{function_name}` that takes the specified parameters as arguments.
    2.  A dictionary named `METADATA` containing the description and a list of parameter dictionaries, exactly as provided in the analysis.

    PYTHON SCRIPT:
    """),
])


class ResearchAgent:
    """
    An agent that researches a property, generates a dummy function, and registers it.
    """
    def __init__(self, llm):
        self.llm = llm
        self.workflow = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgentState)

        graph.add_node("analyze", self.analyze_step)
        graph.add_node("generate_code", self.generate_code_step)
        graph.add_node("register_function", self.register_function_step)

        graph.set_entry_point("analyze")
        graph.add_edge("analyze", "generate_code")
        graph.add_edge("generate_code", "register_function")
        graph.add_edge("register_function", END)

        return graph.compile()

    def analyze_step(self, state: AgentState):
        """Analyzes the search results to extract key information."""
        prompt = ANALYSIS_PROMPT.format(property_name=state["property_name"])
        response = self.llm.invoke(prompt)

        json_match = re.search(r'```json\n({.*?})\n```', response.content, re.DOTALL)
        if json_match:
            analysis_json = json.loads(json_match.group(1))
        else:
            analysis_json = json.loads(response.content)

        return {"analysis": analysis_json}

    def generate_code_step(self, state: AgentState):
        """Generates the Python script for the dummy function."""
        analysis = state["analysis"]
        prompt = CODE_GENERATION_PROMPT.format(**analysis)
        response = self.llm.invoke(prompt)

        code = response.content.replace("```python", "").replace("```", "").strip()
        return {"generated_code": code}

    def register_function_step(self, state: AgentState):
        """Saves the generated code to a new file."""
        function_name = state["analysis"]["function_name"]
        code = state["generated_code"]

        filename = f"dummy_{function_name}.py"
        filepath = os.path.join(FUNCTIONS_DIR, filename)

        with open(filepath, "w") as f:
            f.write(code)

        print(f"Successfully registered new function at {filepath}")
        return {}

    def run(self, property_name: str):
        """Executes the agent's workflow."""
        initial_state = {"property_name": property_name}
        final_state = None
        for s in self.workflow.stream(initial_state):
            final_state = s

        return final_state
