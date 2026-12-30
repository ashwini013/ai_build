import os
import shutil
import warnings
import re
from types import SimpleNamespace
import spacy

from databricks_langchain import ChatDatabricks
from dotenv import load_dotenv

from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_core.documents import Document
try:
    from langchain_classic.chains import RetrievalQA
except ImportError:
    from langchain.chains import RetrievalQA

import pytesseract
import unstructured_pytesseract.pytesseract as unstructured_pytesseract
from pdf2image import convert_from_path
from transformers import (
    BlipForConditionalGeneration,
    BlipForQuestionAnswering,
    BlipProcessor,
    AutoProcessor,
    GroundingDinoModel,
    GroundingDinoProcessor,
    Idefics3ForConditionalGeneration,
)
import torch

#load environment variables from .env file
load_dotenv()

working_dir = os.path.dirname(os.path.abspath(__file__))

tesseract_cmd = os.getenv("TESSERACT_CMD")
if not tesseract_cmd:
    tesseract_cmd = shutil.which("tesseract")
if not tesseract_cmd and os.name == "nt":
    for program_files in (
        os.getenv("ProgramFiles"),
        os.getenv("ProgramFiles(x86)"),
        os.getenv("LOCALAPPDATA"),
    ):
        if program_files:
            candidate = os.path.join(program_files, "Tesseract-OCR", "tesseract.exe")
            if os.path.isfile(candidate):
                tesseract_cmd = candidate
                break

if tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    unstructured_pytesseract.tesseract_cmd = tesseract_cmd

#load the embeddings model
embeddings = HuggingFaceEmbeddings()

#load the databricks model

# llm= ChatGroq(
#     model="llama-3.3-70b-versatile",  # use it when using groq api key
#     temperature=0.0,

# )

llm = ChatDatabricks(
    model="databricks-meta-llama-3-3-70b-instruct",
    max_tokens=500,
) 

vision_model_name = os.getenv(
    "VISION_MODEL_NAME",
    "Salesforce/blip-image-captioning-base",
)
vision_processor = None
vision_model = None
grounding_processor = None
grounding_model = None
vqa_processor = None
vqa_model = None
vlm_processor = None
vlm_model = None
vqa_model_name = os.getenv(
    "VQA_MODEL_NAME",
    "Salesforce/blip-vqa-base",
)
vlm_model_name = os.getenv(
    "VLM_MODEL_NAME",
    "HuggingFaceTB/SmolVLM-Instruct",
)
grounding_model_name = os.getenv(
    "GROUNDING_DINO_MODEL_NAME",
    "IDEA-Research/grounding-dino-base",
)
nlp = None


def load_caption_nlp():
    global nlp
    if nlp is None:
        nlp = spacy.load("en_core_web_sm")
    return nlp


def extract_candidate_labels(caption):
    caption_nlp = load_caption_nlp()
    excluded = {
        "image", "scene", "focus", "element", "variety",
        "side", "middle", "atmosphere", "view", "appearance",
    }
    labels = []
    for token in caption_nlp(caption):
        label = token.lemma_.lower().strip()
        if (
            token.pos_ in {"NOUN", "PROPN"}
            and label not in excluded
            and len(label) >= 3
            and re.fullmatch(r"[a-z][a-z -]*", label)
            and label not in labels
        ):
            labels.append(label)
    return labels[:30]


def load_vision_model():
    global vision_processor, vision_model
    global vqa_processor, vqa_model
    global vlm_processor, vlm_model
    global grounding_processor, grounding_model

    if vision_model is None:
        vision_processor = BlipProcessor.from_pretrained(vision_model_name)
        vision_model = BlipForConditionalGeneration.from_pretrained(vision_model_name)
        vision_model.to("cuda" if torch.cuda.is_available() else "cpu")
        vision_model.eval()

        vqa_processor = BlipProcessor.from_pretrained(vqa_model_name)
        vqa_model = BlipForQuestionAnswering.from_pretrained(vqa_model_name)
        vqa_model.to("cuda" if torch.cuda.is_available() else "cpu")
        vqa_model.eval()

        vlm_processor = AutoProcessor.from_pretrained(vlm_model_name)
        vlm_model = Idefics3ForConditionalGeneration.from_pretrained(
            vlm_model_name,
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        vlm_model.to("cuda" if torch.cuda.is_available() else "cpu")
        vlm_model.eval()

        grounding_processor = GroundingDinoProcessor.from_pretrained(
            grounding_model_name
        )
        grounding_model = GroundingDinoModel.from_pretrained(
            grounding_model_name
        )
        grounding_model.to("cuda" if torch.cuda.is_available() else "cpu")
        grounding_model.eval()


def run_smolvlm(image, question):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        }
    ]
    prompt = vlm_processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
    )
    inputs = vlm_processor(
        text=prompt,
        images=[image],
        return_tensors="pt",
    ).to(vlm_model.device)
    with torch.inference_mode():
        generated_ids = vlm_model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
        )
    generated_text = vlm_processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0].strip()
    if "Assistant:" in generated_text:
        generated_text = generated_text.rsplit("Assistant:", 1)[1].strip()
    return generated_text


def verify_labels_with_grounding_dino(image, candidate_labels):
    if not candidate_labels:
        return []

    unique_labels = list(dict.fromkeys(candidate_labels))
    prompt = " . ".join(unique_labels) + " ."
    inputs = grounding_processor(
        images=image,
        text=prompt,
        return_tensors="pt",
    ).to(grounding_model.device)

    with torch.inference_mode():
        outputs = grounding_model(**inputs)

    logits = getattr(outputs, "encoder_logits", None)
    pred_boxes = getattr(outputs, "encoder_pred_boxes", None)
    if logits is None or pred_boxes is None:
        raise RuntimeError(
            "Grounding DINO did not return encoder logits and predicted boxes."
        )

    compatible_outputs = SimpleNamespace(
        logits=logits,
        pred_boxes=pred_boxes,
    )
    results = grounding_processor.post_process_grounded_object_detection(
        outputs=compatible_outputs,
        input_ids=inputs.input_ids,
        threshold=0.35,
        text_threshold=0.25,
        target_sizes=[image.size[::-1]],
    )

    verified = []
    for result in results:
        labels = result.get("text_labels") or result.get("labels", [])
        scores = result.get("scores", [])
        for label, score in zip(labels, scores):
            label = str(label).strip()
            if label and float(score) >= 0.35 and label not in verified:
                verified.append(label)
    return verified


def describe_pdf_images(file_path):
    load_vision_model()
    page_images = convert_from_path(file_path, dpi=150)
    descriptions = []

    with torch.inference_mode():
        for page_number, image in enumerate(page_images, start=1):
            inputs = vision_processor(images=image, return_tensors="pt")
            inputs = {
                name: value.to(vision_model.device)
                for name, value in inputs.items()
            }
            output_ids = vision_model.generate(**inputs, max_new_tokens=100)
            caption = vision_processor.decode(
                output_ids[0],
                skip_special_tokens=True,
            ).strip()

            detailed_caption = ""
            try:
                detailed_caption = run_smolvlm(
                    image,
                    "Describe the image in detail, including visible people, "
                    "animals, objects, text, scenery, and interactions.",
                )
            except Exception as exc:
                detailed_caption = ""
                warnings.warn(
                    f"SmolVLM detailed caption failed for PDF page "
                    f"{page_number}: {exc}",
                    RuntimeWarning,
                )

            candidate_labels = []
            if detailed_caption:
                try:
                    candidate_labels = extract_candidate_labels(detailed_caption)
                except Exception as exc:
                    candidate_labels = []
                    warnings.warn(
                        f"spaCy candidate-label extraction failed for PDF page "
                        f"{page_number}: {exc}",
                        RuntimeWarning,
                    )

            labels = verify_labels_with_grounding_dino(
                image,
                candidate_labels,
            )

            visual_answers = []
            visual_questions = (
                "What animals are visible?",
                "What objects are visible?",
                "What scene is shown?",
            )
            for question in visual_questions:
                vqa_inputs = vqa_processor(
                    images=image,
                    text=question,
                    return_tensors="pt",
                )
                vqa_inputs = {
                    name: value.to(vqa_model.device)
                    for name, value in vqa_inputs.items()
                }
                vqa_output_ids = vqa_model.generate(
                    **vqa_inputs,
                    max_new_tokens=40,
                )
                answer = vqa_processor.decode(
                    vqa_output_ids[0],
                    skip_special_tokens=True,
                ).strip()
                if answer:
                    visual_answers.append(f"{question} Answer: {answer}")

            description_parts = []
            if caption:
                description_parts.append(caption)
            if detailed_caption:
                description_parts.append(
                    "Detailed image description: " + detailed_caption
                )
            if labels:
                description_parts.append(
                    "Detected objects: " + ", ".join(labels)
                )
            if visual_answers:
                description_parts.extend(visual_answers)

            if description_parts:
                descriptions.append(
                    Document(
                        page_content=(
                            f"Visual description of PDF page {page_number}: "
                            + ". ".join(description_parts)
                        ),
                        metadata={"page_number": page_number, "source": "pdf_image"},
                    )
                )

    return descriptions

def process_document_to_chroma_db(file_name):
    # Use Unstructured for text, scanned pages and OCR-enabled PDF processing.
    file_path = f"{working_dir}/{file_name}"
    loader = UnstructuredLoader(file_path)
    documents = loader.load()
    documents.extend(describe_pdf_images(file_path))
    # Split the text into chunks for embedding
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    texts = filter_complex_metadata(texts)
    # Store the document chunks in a Chroma vector database
    vecordb = Chroma.from_documents(
        documents=texts, 
        embedding=embeddings,
        persist_directory=f"{working_dir}/doc_vectorstore"
        )
    return 0

def answer_question(user_question, chat_history=None):
    # Load the persistent Chroma vector database
    vectordb = Chroma(
        persist_directory=f"{working_dir}/doc_vectorstore", 
        embedding_function=embeddings
        )
    # Create a retriever for document search
    retriever = vectordb.as_retriever()

    # Create a RetrievalQA chain to answer questions based on the retrieved documents
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        # return_source_documents=True
    )
    history_text = ""
    if chat_history:
        history_lines = [
            f"{message['role'].capitalize()}: {message['content']}"
            for message in chat_history[-6:]
        ]
        history_text = "\n".join(history_lines)

    query = user_question
    if history_text:
        query = (
            "Previous conversation:\n"
            f"{history_text}\n\n"
            "Answer the latest follow-up question using the document "
            "and the previous conversation when useful:\n"
            f"{user_question}"
        )

    response = qa_chain.invoke({"query": query})
    answer = response["result"]

    return answer