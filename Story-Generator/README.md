📖 AI Story Generator using Fine-Tuned DistilGPT2
An end-to-end Generative AI Story Generator built by fine-tuning DistilGPT2 on the WritingPrompts dataset. The project includes a FastAPI backend and a responsive HTML/CSS/JavaScript frontend for real-time story generation.
________________________________________
🚀 Project Overview
This project demonstrates the complete workflow of developing a Generative AI application:
•	Fine-tuning a pre-trained language model (DistilGPT2)
•	Training on the WritingPrompts dataset
•	GPU-accelerated training using an NVIDIA RTX 3050
•	Model checkpointing and saving
•	REST API using FastAPI
•	Interactive web frontend for story generation
________________________________________
✨ Features
•	🧠 Fine-tuned DistilGPT2 language model
•	⚡ GPU-accelerated training with CUDA
•	🌐 FastAPI REST API
•	💻 Interactive web interface
•	📖 Generate creative stories from user prompts
•	📏 Adjustable story length (Short / Medium / Long)
•	💾 Model checkpoint saving
•	🔄 Resume training support
•	📂 Modular project structure
________________________________________
🛠️ Technologies Used
Category	Technology
Programming Language	Python
Deep Learning	PyTorch
NLP	Hugging Face Transformers
Dataset	WritingPrompts
API Framework	FastAPI
Frontend	HTML, CSS, JavaScript
GPU	NVIDIA RTX 3050 (CUDA)
Model	DistilGPT2
________________________________________
📂 Project Structure
Story-Generator/
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── app.py
├── model_loader.py
├── train.py
├── generate.py
├── dataset.py
├── model.py
├── utils.py
├── config.py
│
├── model/
├── checkpoints/
├── dataset/
│
├── requirements.txt
├── README.md
└── .gitignore
________________________________________
⚙️ Installation
1. Clone the repository
git clone https://github.com/YOUR_USERNAME/AI-Story-Generator.git
cd AI-Story-Generator
________________________________________
2. Create a Virtual Environment
Windows
python -m venv venv
venv\Scripts\activate
Linux / macOS
python3 -m venv venv
source venv/bin/activate
________________________________________
3. Install Dependencies
pip install -r requirements.txt
________________________________________
📊 Dataset
This project uses the WritingPrompts dataset for fine-tuning.
Place the dataset inside:
dataset/stories.csv
________________________________________
🏋️ Training the Model
Run:
python train.py
The training script:
•	Loads the dataset
•	Tokenizes the text
•	Fine-tunes DistilGPT2
•	Saves checkpoints
•	Stores the final model in the model/ directory
________________________________________
🤖 Generate Stories
Run:
python generate.py
Example prompt:
A dragon discovers a magical pen hidden inside an ancient cave.
________________________________________
🌐 Run the API
Start the FastAPI server:
uvicorn app:app --reload
Open:
http://127.0.0.1:8000/docs
to access the interactive Swagger documentation.
________________________________________
💻 Run the Frontend
Open the frontend folder using VS Code Live Server or any local web server.
Example:
http://127.0.0.1:5500
The frontend communicates with the FastAPI backend to generate stories.
________________________________________
📈 Training Summary
•	Model: DistilGPT2
•	Dataset: WritingPrompts
•	Training Samples: 10,000 stories
•	Epochs: 2
•	Hardware: NVIDIA RTX 3050 Laptop GPU (6 GB)
________________________________________
📸 Screenshots
Home Page
![alt text](<Screenshot 2026-06-27 213753.png>)
________________________________________
Story Generation
 ![alt text](<Screenshot 2026-06-27 214010.png>)
________________________________________
FastAPI Swagger UI
 ![alt text](<Screenshot 2026-06-27 213734-2.png>)
________________________________________
🔮 Future Improvements
•	Fine-tune on 50,000+ stories
•	Implement LoRA (PEFT) fine-tuning
•	Support larger language models
•	Story history
•	User authentication
•	Deploy to Render or Hugging Face Spaces
•	Docker support
•	Theme customization
________________________________________
🎯 Learning Outcomes
Through this project I learned:
•	Fine-tuning transformer-based language models
•	Dataset preprocessing and tokenization
•	GPU training using CUDA
•	Model checkpointing and saving
•	REST API development with FastAPI
•	Frontend-backend integration
•	Building complete AI-powered web applications
________________________________________
👨‍💻 Author
Fahad Aboobacker N S
Feel free to connect or contribute to this project.
________________________________________
⭐ Support
If you found this project useful, consider giving it a ⭐ on GitHub.
