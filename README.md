Here is a comprehensive, professional **README.md** file for your project. You can create a file named `README.md` in your Google Drive project folder and paste this content directly into it.

---

# 🎨 Semantic-Guided Generative Editing
### Targeted Image Manipulation via Mask-Controlled Diffusion Models

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Diffusers-orange)](https://huggingface.co/docs/diffusers/index)
[![Gradio](https://img.shields.io/badge/Gradio-UI-brand)](https://gradio.app/)

**Semantic-Guided Generative Editing** is an end-to-end Computer Vision pipeline that bridges the gap between precise user intent and stochastic generative AI. By combining state-of-the-art **Semantic Segmentation** (SegFormer) with **Conditional Diffusion Models** (ControlNet Inpainting), this system allows users to logically select objects in an image (e.g., "the car," "the person") and transform them using text prompts while strictly preserving the surrounding context.

---

## 🚀 Key Features

*   **🧠 Intelligent Scene Understanding:** Utilizes `SegFormer-b5` to parse complex scenes into 150+ semantic categories, offering pixel-perfect boundary detection.
*   **🎯 Precise Targeted Editing:** Enables users to select specific objects via an interactive UI. The system generates binary and control masks automatically—no manual brushing required.
*   **🎨 Photorealistic Inpainting:**Leverages the `StableDiffusionControlNetInpaintPipeline` to ensure seamless blending, correct lighting integration, and preservation of background context.
*   **💾 Optimized for Free-Tier Colab:** Features a custom **Sequential Resource Architecture** that dynamically loads and unloads models to run heavy SOTA pipelines within the 15GB VRAM limit of Google Colab.
*   **📊 Quantitative Evaluation:** Integrated **CLIP Score** metric to scientifically measure the semantic alignment between the generated edit and the text prompt.

---

## 🖼️ Gallery

| Input Image | Semantic Segmentation | User Selection | Final Output |
| :---: | :---: | :---: | :---: |
| *(Original Street Scene)* | *(SegFormer-b5 Map)* | *Selection: "Car"* | *Prompt: "Cybernetic F1 Car"* |
| ![Input](https://via.placeholder.com/200x200?text=Input) | ![Seg](https://via.placeholder.com/200x200?text=Segmentation) | ![Mask](https://via.placeholder.com/200x200?text=Mask) | ![Output](https://via.placeholder.com/200x200?text=Output) |

*(Note: Replace placeholders with your actual screenshots)*

---

## 🛠️ System Architecture

The pipeline operates in two distinct, sequential stages to maximize resource efficiency:

1.  **Vision Stage (Analysis):**
    *   **Input:** Raw Image.
    *   **Model:** `nvidia/segformer-b5-finetuned-ade-640-640`.
    *   **Output:** Semantic Map + Object Dictionary.
    *   *Action:* Model is unloaded from VRAM immediately after inference.

2.  **Generative Stage (Synthesis):**
    *   **Input:** Original Image + Binary Mask + Color Control Mask + Text Prompt.
    *   **Models:** `runwayml/stable-diffusion-inpainting` + `lllyasviel/control_v11p_sd15_seg`.
    *   **Output:** Final Edited Image.

---

## 📂 Project Structure

The project is designed to run from **Google Drive** to ensure persistent storage of heavy model weights and code.

```text
CV_Project/
├── app.py                     # Main Gradio application entry point
├── Launcher.ipynb             # Jupyter Notebook for setup & launching
├── benchmark_coco.py          # Automated evaluation script
├── modules/                   # Custom Python modules
│   ├── segmentation_module.py # SegFormer logic & mask generation
│   ├── generation_module.py   # ControlNet Inpainting pipeline & VRAM handling
│   └── evaluation_module.py   # CLIP Score calculation
└── models/                    # Persistent cache for downloaded models
```

---

## 💻 How to Run on Google Colab

This project requires **Google Drive** integration to cache models and store modules.

### **Step 1: Drive Setup**
1.  Open your Google Drive.
2.  Create a folder named `CV_Project`.
3.  Inside `CV_Project`, create a folder named `modules`.
4.  Upload the `.py` files (`app.py` to root, module files to `modules/`) provided in the repository.

### **Step 2: The Launcher**
1.  Upload `Launcher.ipynb` to the `CV_Project` folder.
2.  Right-click `Launcher.ipynb` and select **Open with > Google Colab**.

### **Step 3: Execution**
In the Colab interface:
1.  **Run Cell 1:** Mounts Google Drive and sets up system paths.
2.  **Run Cell 2:** Installs necessary dependencies (`diffusers`, `transformers`, `gradio`, etc.).
3.  **Run Cell 3:** Launches the `app.py` script.

Wait for the output to display:
`Running on public URL: https://xxxx.gradio.live`

**Click the link** to open the interactive web interface.

---

## 🧪 Benchmarking & Evaluation

To reproduce the scientific results presented in our report:

1.  Open `Launcher.ipynb` in Colab.
2.  Create a new code cell.
3.  Run the benchmark script:
    ```python
    !python benchmark_coco.py
    ```
4.  This will stream images from the **COCO Validation Set**, specifically search for vehicles, apply edits, and generate a `benchmark_results.csv` file with CLIP scores.

---

## 👥 Contributors

*   **Mandeep Andey**: *System Architect & Segmentation Specialist.* Designed the sequential VRAM optimization strategy, evaluated SegFormer architectures, and led the technical documentation.
*   **Shiva Teja Panjala**: *Generative Engineer & Evaluation Lead.* Engineered the ControlNet Inpainting integration, resolved tensor dimensionality mismatches, and developed the CLIP-based quantitative evaluation framework.
*   **Uday Kiran Kothapalli**: *Project Lead.*

---

## 📜 License & Acknowledgements

*   **Stable Diffusion v1.5 Inpainting** by RunwayML.
*   **SegFormer** by NVIDIA.
*   **ControlNet** by lllyasviel.
*   **ADE20K Dataset** for semantic segmentation training.

---