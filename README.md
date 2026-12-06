# GreenThumb

## GreenThumb is a AI application designed to help gardening enthusiasts track their plants, manage watering schedules, and share tips with a community of fellow gardeners.
### Features
- Plant tracking: Add and manage your plants with detailed information.
- Watering schedules: Set reminders for watering your plants based on their specific needs.
- Community sharing: Share tips, photos, and experiences with other gardeners.

### Installation
To set up the GreenThumb application locally, follow these steps:
1. Clone the repository:
   ```
   git clone
    ```
the requiments.txt file to install the necessary dependencies, fixed version in order to avoid problem with future updates, and ensure compatibility with the application.
   ```
pip install -r requirements.txt
   ```
### check and format code while developing
   ```
ruff check .   
ruff format --check src
ruff format .
   ```
Start with k=3 (or 4) to balance recall and token budget in the ReAct loop, then evaluate it with RAGAS in Step 8 —
if LLMContextRecall is below 0.80, increase k from 3 to 5 (or add a reranker), demonstrating a metrics-driven approach.
