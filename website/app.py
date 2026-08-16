from flask import Flask, request
import os
app = Flask(__name__)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return 'No file part', 400

    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400

    # Specify the directory where you want to save the uploaded files
    upload_folder = r'C:\Mrunmay\Major_Project_Code\website\datasets'
    if not os.path.exists(upload_folder):
        os.makedirs(upload_folder)

    file.save(os.path.join(upload_folder, file.filename))
    return 'File uploaded successfully', 200

if __name__ == '__main__':
    app.run(debug=True)

