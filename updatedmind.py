import os
import re
import nltk
import logging
from pypdf import PdfReader
import docxpy
from graphviz import Digraph
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.probability import FreqDist

# -------------------- Logging Setup --------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] - %(message)s",
)


# -------------------- NLTK Data Setup --------------------
def setup_nltk():
    """Ensure NLTK resources are available."""
    required = {
        "punkt": "tokenizers/punkt",
        "stopwords": "corpora/stopwords",
        "averaged_perceptron_tagger": "taggers/averaged_perceptron_tagger"
    }
    for package, path in required.items():
        try:
            nltk.data.find(path)
        except LookupError:
            logging.info(f"Downloading missing NLTK resource: {package}")
            nltk.download(package, quiet=True)
    logging.info("NLTK setup complete.")


setup_nltk()


# -------------------- Text Extraction --------------------
def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF file."""
    reader = PdfReader(pdf_path)
    return "\n".join(
        page.extract_text() for page in reader.pages if page.extract_text()
    )


def extract_text_from_docx(docx_path):
    """Extracts text from a DOCX file."""
    return docxpy.process(docx_path)


# -------------------- Text Cleaning --------------------
def clean_text(text):
    """Removes non-alphabetic characters for concept extraction."""
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# -------------------- Concept Extraction --------------------
def extract_concepts(text, max_concepts=20):
    """Extracts key concepts using NLTK POS tagging."""
    stop_words = set(stopwords.words("english"))
    words = word_tokenize(text.lower())

    filtered = [w for w in words if w.isalpha() and len(w) > 3 and w not in stop_words]
    tagged = nltk.pos_tag(filtered)

    keywords = [word for word, tag in tagged if tag.startswith(("NN"))]
    freq_dist = FreqDist(keywords)

    return [word.title() for word, _ in freq_dist.most_common(max_concepts)]


# -------------------- Tree Relation Builder --------------------
def build_tree_relations(concepts, branching_factor=2):
    """Dynamically builds hierarchical relationships."""
    if not concepts:
        return {}, []

    nodes = {"root": [concepts[0]]}
    relations = []

    queue = [concepts[0]]
    remaining = concepts[1:]

    level_index = 1
    while queue and remaining:
        next_queue = []
        nodes[f"level{level_index}"] = []
        for parent in queue:
            for _ in range(branching_factor):
                if remaining:
                    child = remaining.pop(0)
                    relations.append({"source": parent, "target": child})
                    next_queue.append(child)
                    nodes[f"level{level_index}"].append(child)
        queue = next_queue
        level_index += 1

    return nodes, relations


# -------------------- Mind Map Generator (Hierarchical Dark Style) --------------------
def create_mindmap(nodes, relations, output_filename, output_format="pdf"):
    """Generates and saves a hierarchical mind map with a dark, tree-like structure."""
    # Use 'dot' engine for hierarchical layouts
    graph = Digraph("MindMap", format=output_format, engine="dot")

    # --- Style Attributes for Left-to-Right Dark Tree ---
    graph.attr(
        rankdir="LR",  # Left-to-Right layout
        splines="curved",  # Curved edges
        bgcolor="#1E1E1E",  # Dark background
        fontcolor="#FFFFFF",
        fontname="Helvetica"
    )

    graph.node_attr.update(
        style="rounded,filled",
        shape="box",
        fillcolor="#2D2D2D",
        fontcolor="#E0E0E0",
        color="#8A8A8A",  # Border color
        penwidth="1"
    )

    graph.edge_attr.update(
        color="#6D6D6D",  # Lighter grey edges
        arrowhead="vee",
        arrowsize="0.7"
    )

    # --- Add nodes ---
    # Root node has a distinct style
    if nodes.get("root"):
        root_node = nodes["root"][0]
        graph.node(
            root_node,
            _attributes={'fillcolor': '#4A4A4A'}
        )

    # Add all other nodes
    for i in range(1, len(nodes)):
        for node in nodes.get(f"level{i}", []):
            graph.node(node)

    # Add relations
    for rel in relations:
        graph.edge(rel["source"], rel["target"])

    try:
        output_path = graph.render(output_filename, view=True, cleanup=True)
        logging.info(f"Mind map generated and opened: {output_path}")
    except Exception as e:
        logging.error(f"Failed to render graph. Is Graphviz installed and in your PATH? Error: {e}")


# -------------------- Main Application Logic --------------------
def process_file(filepath, max_concepts=25, branching_factor=3):
    logging.info(f"Processing file: {filepath}")
    if not os.path.exists(filepath):
        logging.error(f"File not found: {filepath}")
        return

    try:
        if filepath.lower().endswith(".pdf"):
            raw_text = extract_text_from_pdf(filepath)
        elif filepath.lower().endswith(".docx"):
            raw_text = extract_text_from_docx(filepath)
        else:
            logging.error("Unsupported file format. Use PDF or DOCX.")
            return

        clean_text_data = clean_text(raw_text)
        concepts = extract_concepts(clean_text_data, max_concepts=max_concepts)

        if not concepts:
            logging.warning("No significant concepts found.")
            return

        nodes, relations = build_tree_relations(concepts, branching_factor)
        output_filename = os.path.splitext(filepath)[0] + "_mindmap"
        create_mindmap(nodes, relations, output_filename)

    except Exception as e:
        logging.error(f"An unexpected error occurred during processing: {e}")


# -------------------- Run Script --------------------
if __name__ == "__main__":
    # Replace with your file (must be in the same folder or give full path)
    file_to_process = "your_file.pdf"  # 👈 CHANGE THIS
    process_file(file_to_process, max_concepts=20, branching_factor=3)

