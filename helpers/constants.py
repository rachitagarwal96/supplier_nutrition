from langchain_google_vertexai import ChatVertexAI

# Initialize LLM
PROJECT_ID_LLM = 'hrl-dev-genai'
LOCATION = 'us-central1'
MODEL_NAME = "gemini-2.5-flash"

llm = ChatVertexAI(
    model_name=MODEL_NAME,
    project=PROJECT_ID_LLM,
    location=LOCATION,
    temperature=0.0,
    request_timeout=1000,
)

MODEL_NAME_PRO = "gemini-2.5-pro"

llm_pro = ChatVertexAI(
    model_name=MODEL_NAME_PRO,
    project=PROJECT_ID_LLM,
    location=LOCATION,
    temperature=0.0,
    request_timeout=1000,
)

GCP_PROJECT = 'hrl-dev-ds'
DATASET_ID = "supplier_nutrition_extraction"
TABLE_NAME = "supplier_product_extraction"