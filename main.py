from sqlalchemy import create_engine
import streamlit as st
import Functions as func
import Train as train
import pandas as pd
import os
from PIL import Image
import numpy as np
import tensorflow as tf
import base64



# Establish the database connection

try:
    engine = func.alchemy_connection('ODBC Driver 17 for SQL Server', '10.240.22.180', 'Transition2_Staging', 'AppUser', 'LIcludUser@098')
except Exception as e:
    st.write("Database Not Connected")
    st.stop() 



# Initialize session state for authentication and button states

if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False

if 'add_criminal' not in st.session_state:
    st.session_state.add_criminal = False

if 'check_criminal' not in st.session_state:
    st.session_state.check_criminal = False


if 'model_train' not in st.session_state:
    st.session_state.model_train = False


# Sidebar for user login

with st.sidebar:
    st.markdown("<h1 style='text-align: center; color:green; font-size:20px; margin-top:-70px'>User Login</h1>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        username = st.text_input("Username", disabled=False)
    with col2:
        password = st.text_input("Password", type="password", disabled=False)
        
    if st.button("Login", use_container_width=True):
        
        res = func.CheckDatabase(username, password, engine)
        
        if res:
            st.session_state.authenticated = True
            st.success("Login successful..!")
        else:
            st.session_state.authenticated = False
            st.error("Login Failed..try again..!")



# Main content after successful login

if st.session_state.authenticated:
    st.markdown("<h1 style='text-align: center; color:red; font-size:50px;'>NarcoticsNet</h1>", unsafe_allow_html=True)
    
    st.divider() 
    
    col8, col9, col10, col11, col12, col13, col13 = st.columns([1, 1, 4, 5, 4, 1, 1])
    
    with col10:
        if st.button("Add Criminals", use_container_width=True):
            st.session_state.add_criminal = True
            st.session_state.check_criminal = False
            st.session_state.model_train = False
  
    with col11:
        if st.button("Face Detection", use_container_width=True):
            st.session_state.check_criminal = True
            st.session_state.add_criminal = False
            st.session_state.model_train = False
            
    with col12:
        if st.button("Retrain the model", use_container_width=True):
            st.session_state.model_train = True
            st.session_state.check_criminal = False
            st.session_state.add_criminal = False



    # Display relevant sections based on button clicks
    if st.session_state.add_criminal:
        with st.container():
            with st.form("criminal_from"):
                ArrestNo = st.number_input("ArrestNo", min_value=0, max_value=10000, value=0, step=1)
                Name = st.text_input("Full Name")
                AliasName = st.text_input("Alias Name")
                DOB = st.date_input("Date of Birth")
                gender = st.selectbox("Gender",('Male','Female'))
                nationality = st.text_input("Nationality")
                religion = st.selectbox("Religion",('Buddhist','Catholic','Hindu','Islam'))
                hometown = st.text_input("HomeTown")
                arrestDate = st.date_input("Arrest Date")
                arrestReason = st.text_input("Arrest Reason")
                arrestPlace = st.text_input("Arrest Place")
                
                uploaded_image = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
                
                submitted = st.form_submit_button("Submit")
                # if submitted:
                if uploaded_image is not None and AliasName is not None:
                    if submitted:
                        # Creating the dataframe
                        data = {
                            "ArrestNo": [ArrestNo],
                            "Name": [Name],
                            "AliasName": [AliasName],
                            "DOB": [DOB],
                            "Gender": [gender],
                            "Nationality": [nationality],
                            "Religion": [religion],
                            "Hometown": [hometown],
                            "ArrestDate": [arrestDate],
                            "ArrestReason": [arrestReason],
                            "ArrestPlace": [arrestPlace],
                            "ImageName" : [uploaded_image.name]
                        }

                        Criminal_df = pd.DataFrame(data)
                        try:
                            Criminal_df.to_sql(name='CriminalData', schema= 'dbo', con=engine, if_exists='append', index=False)
                            st.success("Database Updated : {}".format(AliasName))
                        except Exception as e:
                            st.error("Database Update Failed..")
                        
                        # save image to traindata folder
                        
                        try:
                            savePath = 'D:/04_Personal_Files/Python/FaceDetection-Criminal/Images/Train/'                    
                            ArrestNostr = str(ArrestNo)
                            imagepath = os.path.join(savePath +'/', ArrestNostr)
                            
                            if not os.path.exists(imagepath):
                                os.makedirs(imagepath)
                                
                            file_path = os.path.join(imagepath, uploaded_image.name)
    
                            with open(file_path, "wb") as f:
                                f.write(uploaded_image.getbuffer())      
                                st.success(f"Saved file : {uploaded_image.name}")
                                
                        except:
                            st.error("File Saving Failed..")
                            

        # if st.button("Load ML Model"):
        #     st.session_state.model_train = True
        #     try:
        #         train.train_main()
        #         st.success("Model training has been successfully finished")
        #     except:
        #         st.error("Model training Failed...")
 
 
 
 

    if st.session_state.check_criminal:
        with st.container():
            Face_image = st.file_uploader("Add Image", type=["jpg", "jpeg", "png"])
            if Face_image is not None:
                st.image(Face_image, use_column_width=True)
                
                model = train.LoadModel("Model")
                imageSize = (128,128)
                img_array = np.array(Image.open(Face_image))
                
                img_resized = tf.image.resize(img_array , imageSize)
                img_scaled = img_resized/255
                
                img_expandDims = np.expand_dims(img_scaled, 0)
                Pred_Val = model.predict(img_expandDims)
                
                flattened_array= Pred_Val[0]
                valuelist = flattened_array.tolist()
                max_value = np.max(valuelist)
                index_of_max_value = valuelist.index(max_value)
                
                index_of_max_value = int(index_of_max_value)
                index = index_of_max_value + 1
                # st.write(index)    
                
                criminalDataDF = func.GetCriminalData(index, engine)
                
                ArrestNo = criminalDataDF['ArrestNo'].values
                Name = criminalDataDF['Name'].values
                AliasName = criminalDataDF['AliasName'].values
                DOB = criminalDataDF['DOB'].values
                Gender = criminalDataDF['Gender'].values
                Nationality = criminalDataDF['Nationality'].values
                Hometown = criminalDataDF['Hometown'].values
                ArrestDate = criminalDataDF['ArrestDate'].values
                ArrestReason = criminalDataDF['ArrestReason'].values
                ArrestPlace = criminalDataDF['ArrestPlace'].values
                # ImageName = criminalDataDF['ImageName'].values
                
                
                if criminalDataDF.empty:               
                    st.write("No Criminal Data...")    
                else:
                    st.write(f"ArrestNo : \n {ArrestNo[0]}")
                    st.write(f"Name : {Name[0]}") 
                    st.write(f"Alias Name : {AliasName[0]}") 
                    st.write(f"DOB : {DOB[0]}") 
                    st.write(f"Gender : {Gender[0]}") 
                    st.write(f"Nationality : {Nationality[0]}") 
                    st.write(f"Hometown : {Hometown[0]}") 
                    st.write(f"ArrestDate : {ArrestDate[0]}") 
                    st.write(f"ArrestReason : {ArrestReason[0]}") 
                    st.write(f"ArrestPlace : {ArrestPlace[0]}") 
                    
                    
    if st.session_state.model_train:

        try:
            train.train_main()
            st.success("Model training has been successfully finished")
        except:
            st.error("Model training Failed...")
