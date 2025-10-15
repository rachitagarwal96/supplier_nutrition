import streamlit as st
import base64
#import PyPDF2
import io
#import fitz  # PyMuPDF for PDF to image conversion


def file_to_base64(file):
    """Convert uploaded file to base64 string."""
    encoded_string = base64.b64encode(file.getvalue()).decode("utf-8")
    return encoded_string


def image_to_base64(image_file):
    """Convert uploaded image file to base64 string."""
    encoded_string = base64.b64encode(image_file.getvalue()).decode("utf-8")
    return encoded_string


def combine_files_for_llm(uploaded_files):
    """
    Process multiple uploaded files and prepare them for LLM processing.
    Returns a tuple of (content_parts, file_types) where content_parts is a list
    of content items for the LLM message and file_types is a list of file types processed.
    """
    content_parts = []
    file_types = []

    for file in uploaded_files:
        try:
            # Get file extension safely
            if "." in file.name:
                file_extension = file.name.lower().split(".")[-1]
            else:
                # Fallback to file type detection
                file_extension = "unknown"

            # Detect file type based on content and extension
            file_type = detect_file_type(file, file_extension)
            file_types.append(file_type)

            if file_type == "pdf":
                # Handle PDF files
                pdf_base64 = file_to_base64(file)
                content_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:application/pdf;base64,{pdf_base64}"
                        },
                    }
                )
            elif file_type in ["jpg", "jpeg", "png", "image"]:
                # Handle image files - treat all as JPEG for compatibility
                img_base64 = image_to_base64(file)
                mime_type = "image/jpeg"  # Use JPEG as default for compatibility
                content_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{img_base64}"},
                    }
                )
        except Exception as e:
            st.error(f"Error processing file {file.name}: {str(e)}")
            continue

    return content_parts, file_types


def detect_file_type(file, file_extension):
    """
    Detect file type based on extension and content.
    Returns normalized file type.
    """
    try:
        # Check file extension first
        if file_extension == "pdf":
            return "pdf"
        elif file_extension in ["jpg", "jpeg", "jpe", "jfif"]:
            return "jpeg"
        elif file_extension == "png":
            return "png"

        # For unknown extensions or potential issues, check file content
        file.seek(0)
        header = file.read(10)
        file.seek(0)  # Reset file pointer

        # Check file signatures
        if header.startswith(b"%PDF"):
            return "pdf"
        elif header.startswith(b"\xff\xd8\xff"):  # JPEG signature
            return "jpeg"
        elif header.startswith(b"\x89PNG"):  # PNG signature
            return "png"
        else:
            # Default to image for unknown image-like files
            return "image"

    except Exception:
        # If all fails, return the original extension or default
        return (
            file_extension
            if file_extension in ["pdf", "jpg", "jpeg", "png"]
            else "image"
        )


# not currently used, but kept for fallback
# def convert_pdf_to_images(pdf_file):
#     """Convert PDF pages to images for vision processing."""
#     try:
#         # Reset file pointer to beginning
#         pdf_file.seek(0)

#         # Open PDF with PyMuPDF
#         pdf_document = fitz.open(stream=pdf_file.getvalue(), filetype="pdf")

#         images = []
#         for page_num in range(len(pdf_document)):
#             page = pdf_document.load_page(page_num)
#             # Convert page to image (PNG format)
#             pix = page.get_pixmap()
#             img_data = pix.tobytes("png")

#             # Convert to base64
#             img_base64 = base64.b64encode(img_data).decode("utf-8")
#             images.append(img_base64)

#         pdf_document.close()
#         return images
#     except Exception as e:
#         st.error(f"Error converting PDF to images: {str(e)}")
#         return None


# # not currently used, but kept for fallback
# def extract_text_from_pdf(pdf_file):
#     """Extract text from PDF file as fallback."""
#     try:
#         # Reset file pointer to beginning
#         pdf_file.seek(0)

#         # Create a PDF reader object
#         pdf_reader = PyPDF2.PdfReader(io.BytesIO(pdf_file.getvalue()))

#         # Extract text from all pages
#         text = ""
#         for page_num in range(len(pdf_reader.pages)):
#             page = pdf_reader.pages[page_num]
#             text += page.extract_text()

#         # Check if we got meaningful text (more than just whitespace)
#         if text.strip():
#             return text
#         else:
#             return None
#     except Exception as e:
#         st.error(f"Error extracting text from PDF: {str(e)}")
#         return None