import streamlit as st
import requests

# FastAPI Backend URL
API_URL = "http://localhost:8000/api/v1/process"

st.set_page_config(page_title="Hospital Record Digitizer", layout="centered")

st.title("📄 Hospital Record Digitizer")
st.markdown("Upload a photo of the two-page medical register spread to digitize it.")

uploaded_file = st.file_uploader("Upload Image (JPG/PNG)", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Preview of Uploaded Register", use_column_width=True)
    
    if st.button("Process & Digitize", type="primary"):
        with st.spinner("Extracting and Structuring Data with Llama 3..."):
            
            # Send file to FastAPI
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            
            try:
                # Added a timeout of 120 seconds to prevent the app from hanging if the backend stalls
                response = requests.post(API_URL, files=files, timeout=120)
                
                if response.status_code == 200:
                    st.success("✅ Processing Complete!")
                    
                    # Provide the Excel file for download
                    st.download_button(
                        label="⬇️ Download Excel Data",
                        data=response.content,
                        file_name=f"Digitized_{uploaded_file.name}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
                else:
                    st.error(f"Error processing document: {response.text}")
                    
            except Exception as e:
                st.error(f"Failed to connect to the backend server. Is FastAPI running? Error: {e}")