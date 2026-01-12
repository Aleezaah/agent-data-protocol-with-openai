import os
import sys

# This line helps Python find the 'schema' folder in the current directory
sys.path.append(os.getcwd())

from schema.trajectory import Trajectory
from schema.action.message import MessageAction
from schema.action.code import CodeAction
from schema.observation.text import TextObservation

# 1. Create the container for your data
my_trajectory = Trajectory(
    id="ghibli-test-001",
    content=[]
)

# 2. Add the request (MessageAction)
my_trajectory.content.append(
    MessageAction(content="Convert my photo to Ghibli style.")
)

# 3. Add the step taken (CodeAction)
# You MUST include a 'description' field here
my_trajectory.content.append(
    CodeAction(
        language="python",
        content="replicate.run('ghibli-model', input={'image': 'my_photo.jpg'})",
        description="Executing the Replicate API call to transform the image into Ghibli style."
    )
)
# 4. Add the result (TextObservation)
my_trajectory.content.append(
    TextObservation(content="Success! Image link: https://replicate.delivery/...", source="user")
)

# 5. Save the file
with open("ghibli_workflow.jsonl", "w") as f:
    f.write(my_trajectory.model_dump_json())

print("Done! File 'ghibli_workflow.jsonl' created.")