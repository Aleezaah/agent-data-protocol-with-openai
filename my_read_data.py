import os
import sys
sys.path.append(os.getcwd())
from schema.trajectory import Trajectory

# Load the file you just created
with open("ghibli_workflow.jsonl", "r") as f:
    data = f.read()
    # Turn that text back into a Python Object
    my_memory = Trajectory.model_validate_json(data)

print(f"Memory ID: {my_memory.id}")
print(f"Last thing happened: {my_memory.content[-1].content}")