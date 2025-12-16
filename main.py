import streamlit as st
import sys
import os
import json
import logging
import traceback
from datetime import datetime
import pandas as pd
from typing import Annotated, TypedDict, List, Dict, Any, Optional
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
    BaseMessage,
    ToolMessage,
)

#test rachit push
# --- Basic Logging Configuration ---
# This will help capture more detailed errors in the terminal/logs.
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# Ensure the helper modules can be found
# Note: This assumes a specific project structure.
# If running as a standalone script, helper modules must be in the same directory
# or in the Python path.
try:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from helpers.constants import llm_pro, GCP_PROJECT, DATASET_ID
    from helpers.llm_helpers import (
        get_system_specific_prompts,
        GeneralDescriptionFields,
        GeneralNutrientFields,
        VitaminFields,
        OtherNutrientFields,
    )
    from helpers.data_helpers import combine_files_for_llm
    from helpers.bq_queries import create_nutrition_extraction_tables, insert_content
except ImportError:
    st.error(
        "Failed to import helper modules. Please ensure the 'helpers' directory is correctly placed and accessible."
    )
    # Define dummy constants to allow the app to load without crashing
    GCP_PROJECT = "your-gcp-project-id"
    DATASET_ID = "your_dataset_id"
    st.stop()


# --- Configuration ---
st.set_page_config(page_title="🔬 CPG Nutrition Data Extractor", layout="wide")

# --- New Table Name Constants ---
TABLE_GENERAL_DESCRIPTION = "general_fields"
TABLE_GENERAL_NUTRIENTS = "general_nutrients"
TABLE_VITAMINS = "vitamins"
TABLE_OTHER_NUTRIENTS = "other_nutrients"

# --- Session State Initialization ---
# This is crucial for persisting data across reruns (e.g., when a button is clicked).
if "extraction_complete" not in st.session_state:
    st.session_state.extraction_complete = False
    st.session_state.unique_id = None
    st.session_state.llm_response_general_description = None
    st.session_state.llm_response_general_nutrients = None
    st.session_state.llm_response_vitamins = None
    st.session_state.llm_response_other_nutrients = None


# --- UI ---
st.title("🔬 CPG Nutrition Data Extractor")
st.markdown(
    "Extract nutritional information from supplier documents with system-ready output"
)

# --- Form for File Upload and Extraction Trigger ---
with st.form("extraction_form"):
    uploaded_files = st.file_uploader(
        "Upload one or more files for a single product",
        type=["pdf"],
        accept_multiple_files=True,
        help="Please upload all PDF files for a single product. The Unique ID will be extracted from the first file's name.",
    )
    submitted = st.form_submit_button("🚀 Start Extraction")


# --- Processing Logic ---
# This block runs only when the form is submitted with files.
if submitted and uploaded_files:
    # Reset state for a new extraction
    st.session_state.extraction_complete = False
    unique_id = None
    try:
        file_name = uploaded_files[0].name
        unique_id = file_name.split(" ")[0]
        st.info(f"📄 Extracted Unique ID: **{unique_id}** from file: `{file_name}`")
    except IndexError:
        st.error(
            "Could not extract a Unique ID from the filename. Please ensure the filename has a space after the ID (e.g., 'ID12345 Spec Sheet.pdf')."
        )
        st.stop()

    st.write(f"Processing {len(uploaded_files)} file(s)...")

    content_parts, file_types = combine_files_for_llm(uploaded_files)

    messages = None
    if content_parts:
        if "pdf" in file_types and any(
            ft in ["jpg", "jpeg", "png"] for ft in file_types
        ):
            file_description = "PDF and image files"
        elif "pdf" in file_types:
            file_description = "PDF file(s)"
        else:
            file_description = "image file(s)"

        st.write(f"Analyzing {file_description} using vision model...")
        system_prompt, human_prompt = get_system_specific_prompts()
        full_content = [{"type": "text", "text": human_prompt}] + content_parts
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=full_content),
        ]
    else:
        st.error("No valid files to process.")

    if messages and unique_id:
        try:
            with st.spinner("Extracting data with AI... This may take a moment."):
                llm_structured_general_description = llm_pro.with_structured_output(
                    GeneralDescriptionFields
                )
                llm_structured_general_nutrients = llm_pro.with_structured_output(
                    GeneralNutrientFields
                )
                llm_structured_vitamins = llm_pro.with_structured_output(VitaminFields)
                llm_structured_other_nutrients = llm_pro.with_structured_output(
                    OtherNutrientFields
                )

                st.info("1/4: Extracting general fields...")
                llm_response_general_description = (
                    llm_structured_general_description.invoke(messages)
                )
                st.info("2/4: Extracting nutrient fields...")
                llm_response_general_nutrients = (
                    llm_structured_general_nutrients.invoke(messages)
                )
                st.info("3/4: Extracting vitamins...")
                llm_response_vitamins = llm_structured_vitamins.invoke(messages)
                st.info("4/4: Extracting other nutrients...")
                llm_response_other_nutrients = llm_structured_other_nutrients.invoke(
                    messages
                )

            # Store results in session state to persist them across reruns
            st.session_state.unique_id = unique_id
            st.session_state.llm_response_general_description = (
                llm_response_general_description
            )
            st.session_state.llm_response_general_nutrients = (
                llm_response_general_nutrients
            )
            st.session_state.llm_response_vitamins = llm_response_vitamins
            st.session_state.llm_response_other_nutrients = (
                llm_response_other_nutrients
            )
            st.session_state.extraction_complete = True
            # Rerun the script to immediately show the results section
            st.rerun()

        except Exception as e:
            st.error(f"An error occurred during AI processing: {str(e)}")
            st.write(
                "Please try with a different file or check your API configuration."
            )
            logging.error(f"AI Processing Error: {traceback.format_exc()}")
            st.error(f"Error details: {type(e).__name__}: {str(e)}")

elif submitted:
    st.warning("Please upload at least one file to start the extraction.")


# --- Display and Upload Logic ---
# This block runs only if an extraction has been successfully completed in the session.
if st.session_state.extraction_complete:
    st.success("✅ AI Extraction Complete!")
    st.subheader("🎯 System-Ready Extraction Results")

    # Retrieve data from session state
    unique_id = st.session_state.unique_id
    llm_response_general_description = (
        st.session_state.llm_response_general_description
    )
    llm_response_general_nutrients = st.session_state.llm_response_general_nutrients
    llm_response_vitamins = st.session_state.llm_response_vitamins
    llm_response_other_nutrients = st.session_state.llm_response_other_nutrients

    tab1, tab2, tab3 = st.tabs(
        ["🔍 All Data", "📋 System Export", "☁️ Database Export"]
    )

    with tab1:
        st.subheader("Complete Extracted Data by Category")
        st.write("General Description:")
        with st.expander("Show General Description Extracted", False):
            st.json(llm_response_general_description.model_dump())
        st.dataframe(
            pd.DataFrame([llm_response_general_description.model_dump()]),
            use_container_width=True,
        )

        st.write("General Nutrients:")
        with st.expander("Show General Nutrients Extracted", False):
            st.json(llm_response_general_nutrients.model_dump())
        st.dataframe(
            pd.DataFrame([llm_response_general_nutrients.model_dump()]),
            use_container_width=True,
        )

        st.write("Vitamins:")
        with st.expander("Show Vitamins Extracted", False):
            st.json(llm_response_vitamins.model_dump())
        st.dataframe(
            pd.DataFrame([llm_response_vitamins.model_dump()]),
            use_container_width=True,
        )

        st.write("Other Nutrients:")
        with st.expander("Show Other Nutrients Extracted", False):
            st.json(llm_response_other_nutrients.model_dump())
        st.dataframe(
            pd.DataFrame([llm_response_other_nutrients.model_dump()]),
            use_container_width=True,
        )

    with tab2:
        st.subheader("Combined Data for System Export")
        combined_data = {
            **llm_response_general_description.model_dump(),
            **llm_response_general_nutrients.model_dump(),
            **llm_response_vitamins.model_dump(),
            **llm_response_other_nutrients.model_dump(),
        }
        export_data = {
            key.upper(): value
            for key, value in combined_data.items()
            if value is not None
        }

        if export_data:
            df_export = pd.DataFrame([export_data])
            csv = df_export.to_csv(index=False)
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="📊 Download System CSV",
                    data=csv,
                    file_name=f"{unique_id}_nutrition_data_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                )
            with col2:
                json_data = json.dumps(export_data, indent=2)
                st.download_button(
                    label="📄 Download System JSON",
                    data=json_data,
                    file_name=f"{unique_id}_nutrition_data_{datetime.now().strftime('%Y%m%d')}.json",
                    mime="application/json",
                )
            st.success(
                f"✅ Successfully prepared {len(export_data)} parameters for system import."
            )
        else:
            st.error("❌ No data extracted for export.")

    with tab3:
        st.subheader("Upload to Google BigQuery")
        st.markdown(
            f"This will upload the extracted data to the BigQuery dataset `{DATASET_ID}` with the Unique ID `{unique_id}`."
        )

        if st.button("📤 Upload Data to BigQuery"):
            with st.spinner("Connecting to BigQuery and uploading data..."):
                try:
                    create_nutrition_extraction_tables(GCP_PROJECT, DATASET_ID)
                    st.success(
                        f"✅ Verified/Created tables in BigQuery dataset `{DATASET_ID}`."
                    )

                    responses_and_tables = [
                        (llm_response_general_description, TABLE_GENERAL_DESCRIPTION),
                        (llm_response_general_nutrients, TABLE_GENERAL_NUTRIENTS),
                        (llm_response_vitamins, TABLE_VITAMINS),
                        (llm_response_other_nutrients, TABLE_OTHER_NUTRIENTS),
                    ]

                    all_successful = True
                    for response_obj, table_name in responses_and_tables:
                        st.write("---")
                        st.write(f"Uploading data to table: `{table_name}`")
                        try:
                            # Prepare the data payload for insertion
                            data_to_insert = response_obj.model_dump()
                            data_to_insert["unique_id"] = unique_id
                            data_to_insert["timestamp"] = datetime.utcnow().isoformat()

                            # Attempt to insert the data
                            insertion_result = insert_content(
                                GCP_PROJECT, DATASET_ID, table_name, data_to_insert
                            )

                            if insertion_result:
                                st.success(
                                    f"✅ Data successfully inserted into `{table_name}`."
                                )
                            else:
                                # **IMPROVED LOGGING**: If insertion fails, show the payload
                                all_successful = False
                                st.error(
                                    f"❌ Failed to insert data into `{table_name}`."
                                )
                                logging.error(
                                    f"BQ Insertion Failed for table {table_name}. Payload: {json.dumps(data_to_insert)}"
                                )
                                with st.expander("View Failed Data Payload"):
                                    st.json(data_to_insert)
                                st.info(
                                    "Tip: Check if the data keys and types above match the BigQuery table schema exactly. "
                                    "Common issues include extra fields or mismatched data types (e.g., sending a string for a number field)."
                                )

                        except Exception as e:
                            all_successful = False
                            st.error(
                                f"❌ An exception occurred while inserting data into `{table_name}`: {str(e)}"
                            )
                            # Log the full traceback for detailed debugging
                            logging.error(
                                f"BQ Insertion Exception for table {table_name}: {traceback.format_exc()}"
                            )
                            st.code(traceback.format_exc())

                    st.write("---")
                    if all_successful:
                        st.balloons()
                        st.success("🎉 All data successfully uploaded to BigQuery!")
                    else:
                        st.warning(
                            "⚠️ Some data failed to upload. Please check the logs above for details."
                        )

                except Exception as e:
                    st.error(
                        f"❌ A critical error occurred during the BigQuery operation: {str(e)}"
                    )
                    st.write(
                        "Please check your BigQuery configuration and permissions."
                    )
                    logging.error(
                        f"Critical BQ Error: {traceback.format_exc()}"
                    )
                    st.code(traceback.format_exc())