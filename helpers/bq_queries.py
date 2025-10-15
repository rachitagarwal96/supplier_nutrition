import streamlit as st
import numpy as np
import pandas as pd
from google.cloud import bigquery
from google.api_core import exceptions
from datetime import datetime
import json
from typing import List, Dict, Optional, Any, Annotated, TypedDict
import pytz
import sys
import os
import logging
import traceback
from pydantic import BaseModel, Field
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
    BaseMessage,
    ToolMessage,
)
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# --- Constants and Configuration ---
TABLE_GENERAL_DESCRIPTION = "general_fields"
TABLE_GENERAL_NUTRIENTS = "general_nutrients"
TABLE_VITAMINS = "vitamins"
TABLE_OTHER_NUTRIENTS = "other_nutrients"

# --- Basic Logging Configuration ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# --- BigQuery Helper Functions (from bq_queries.py) ---

def get_bq_client(project_id: str) -> bigquery.Client:
    """Get BigQuery client."""
    return bigquery.Client(project=project_id)


def insert_content(
    project_id: str, dataset_id: str, table_name: str, content_data: Dict
) -> bool:
    """
    Insert a new row into the specified BigQuery table.

    The payload in `content_data` is expected to match the table's schema exactly.
    """
    client = get_bq_client(project_id)
    table_ref = client.dataset(dataset_id).table(table_name)

    # FIX: The `created_at` and `updated_at` fields were removed from this function.
    # The calling code in the Streamlit app prepares the payload, and these
    # extra fields were causing a schema mismatch error on insertion because
    # they are not defined in the BigQuery table schemas.

    try:
        # The insert_rows_json method expects a list of dictionaries.
        errors = client.insert_rows_json(table_ref, [content_data])

        if not errors:
            print(f"Successfully inserted 1 row into {dataset_id}.{table_name}")
            return True
        else:
            # Log the errors for debugging. The Streamlit app can display these.
            print(
                f"Encountered errors while inserting rows into {dataset_id}.{table_name}: {errors}"
            )
            return False
    except exceptions.GoogleAPICallError as e:
        print(f"API error during insertion into {dataset_id}.{table_name}: {e}")
        # Re-raise to allow the calling function to handle the exception.
        raise
    except Exception as e:
        print(f"An unexpected error occurred during insertion: {e}")
        raise


def create_nutrition_extraction_tables(project_id: str, dataset_id: str):
    """
    Creates all required BigQuery tables for the nutrition extraction system.

    This function ensures the specified dataset exists and then creates four
    tables, each corresponding to a different category of extracted nutritional
    data. If the dataset or tables already exist, they are not recreated.

    Args:
        project_id: The Google Cloud project ID.
        dataset_id: The ID of the BigQuery dataset.
    """
    client = get_bq_client(project_id)

    # --- Dataset Creation ---
    dataset_ref = client.dataset(dataset_id)
    try:
        client.get_dataset(dataset_ref)
        print(f"Dataset '{dataset_id}' already exists.")
    except exceptions.NotFound:
        print(f"Dataset '{dataset_id}' not found, creating...")
        try:
            dataset = bigquery.Dataset(dataset_ref)
            dataset.location = "US"  # Set the location for the dataset
            client.create_dataset(dataset, timeout=30)
            print(f"Successfully created dataset '{dataset_id}'.")
        except Exception as e:
            print(f"Failed to create dataset '{dataset_id}': {e}")
            raise

    # --- Schema Definitions ---
    # Each schema includes 'unique_id' and 'timestamp' for data joining and versioning.

    # Schema for general product information
    general_fields_schema = [
        bigquery.SchemaField("unique_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("timestamp", "TIMESTAMP", mode="REQUIRED"),
        bigquery.SchemaField("supplier_name", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("product_name", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("serving_size", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("serving_size_uom", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("servings_per_container", "INTEGER", mode="NULLABLE"),
        bigquery.SchemaField("ingredients", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("were_amounts_per_100g", "BOOLEAN", mode="NULLABLE"),
        bigquery.SchemaField(
            "did_have_to_convert_per_100g", "BOOLEAN", mode="NULLABLE"
        ),
    ]

    # Schema for core macronutrients and general nutrient values
    general_nutrients_schema = [
        bigquery.SchemaField("unique_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("timestamp", "TIMESTAMP", mode="REQUIRED"),
        bigquery.SchemaField("calorie", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("calorie_fats", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("calorie_fats_sat", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("fats", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("fats_sat", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("fats_trans", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("fats_polyunsat", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("fats_monounsat", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("cholesterol", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("na", "FLOAT", mode="NULLABLE", description="Sodium"),
        bigquery.SchemaField("k", "FLOAT", mode="NULLABLE", description="Potassium"),
        bigquery.SchemaField("carbohydrates", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("fiber", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("sugars", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("added_sugars", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("protein", "FLOAT", mode="NULLABLE"),
    ]

    # Schema for vitamins and key minerals (Calcium, Iron)
    vitamins_schema = [
        bigquery.SchemaField("unique_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("timestamp", "TIMESTAMP", mode="REQUIRED"),
        bigquery.SchemaField("vit_a", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("vit_a_lr", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("vit_c", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("ca", "FLOAT", mode="NULLABLE", description="Calcium"),
        bigquery.SchemaField("fe", "FLOAT", mode="NULLABLE", description="Iron"),
        bigquery.SchemaField("vit_d", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("vit_d_lr", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("vit_e", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("vit_e_lr", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("vit_k", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("thiamin", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("riboflavin", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("niacin", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("vit_b6", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("folate", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("vit_b12", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("biotin", "FLOAT", "NULLABLE"),
        bigquery.SchemaField("pantothenic_acid", "FLOAT", mode="NULLABLE"),
    ]

    # Schema for other minerals and miscellaneous nutrient fields
    other_nutrients_schema = [
        bigquery.SchemaField("unique_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("timestamp", "TIMESTAMP", mode="REQUIRED"),
        bigquery.SchemaField("i", "FLOAT", mode="NULLABLE", description="Iodine"),
        bigquery.SchemaField("mg", "FLOAT", mode="NULLABLE", description="Magnesium"),
        bigquery.SchemaField("zn", "FLOAT", mode="NULLABLE", description="Zinc"),
        bigquery.SchemaField("selenium", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("cu", "FLOAT", mode="NULLABLE", description="Copper"),
        bigquery.SchemaField("mn", "FLOAT", mode="NULLABLE", description="Manganese"),
        bigquery.SchemaField("chloride", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("moisture", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("caffeine", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("omega_3", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("omega_6", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("phosphorus", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("chromium", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("molybdenum", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("fiber_insol", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("fiber_sol", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("folic_acid_dfe", "FLOAT", mode="NULLABLE"),
    ]

    # List of tables to create with their corresponding schemas
    tables_to_create = [
        (TABLE_GENERAL_DESCRIPTION, general_fields_schema),
        (TABLE_GENERAL_NUTRIENTS, general_nutrients_schema),
        (TABLE_VITAMINS, vitamins_schema),
        (TABLE_OTHER_NUTRIENTS, other_nutrients_schema),
    ]

    # --- Table Creation Loop ---
    for table_name, schema in tables_to_create:
        table_ref = dataset_ref.table(table_name)
        try:
            client.get_table(table_ref)
            print(f"Table '{table_name}' already exists.")
        except exceptions.NotFound:
            print(f"Table '{table_name}' not found, creating...")
            try:
                table = bigquery.Table(table_ref, schema=schema)
                client.create_table(table)
                print(f"Successfully created table '{table_name}'.")
            except Exception as e:
                print(f"Failed to create table '{table_name}': {e}")
                raise


def read_existing_data_from_biqquery(project_id, dataset_id, table_id):
    """
    Reads existing data from a BigQuery table.

    Args:
        project_id (str): Google Cloud project ID.
        dataset_id (str): BigQuery dataset ID.
        table_id (str): BigQuery table ID.

    Returns:
        pd.DataFrame: DataFrame containing the data from the specified BigQuery table.
    """
    client = bigquery.Client(project=project_id)
    query = f"SELECT * FROM `{project_id}.{dataset_id}.{table_id}`"
    df = client.query(query).to_dataframe()
    return df