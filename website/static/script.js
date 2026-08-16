document.addEventListener('DOMContentLoaded', function() {
    var form = document.getElementById('uploadForm');
    form.addEventListener('submit', function(event) {
        event.preventDefault();
        var formData = new FormData(form);
        var xhr = new XMLHttpRequest();
        xhr.open('POST', '/upload', true);
        xhr.onload = function() {
            if (xhr.status === 200) {
                console.log('File uploaded successfully');
                // Optionally, perform actions after successful upload
            } else {
                console.error('Error uploading file');
                // Optionally, handle errors here
            }
        };
        xhr.upload.onprogress = function(event) {
            var progress = Math.round((event.loaded / event.total) * 100);
            console.log('Upload progress: ' + progress + '%');
            // Optionally, update progress bar or display upload progress
        };
        xhr.send(formData);
    });
});
