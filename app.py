import io
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

st.set_page_config(page_title="PyTorch Digit Classifier", page_icon="🔢", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem}
[data-testid="stMetric"] {background: #f3f5fa; padding: 14px; border-radius: 12px}
</style>
""", unsafe_allow_html=True)

st.title("🔢 Handwritten Digit Classifier")
st.caption("A PyTorch feed-forward neural network for recognizing handwritten digits.")

# -------------------- Sidebar settings --------------------
with st.sidebar:
    st.header("Training settings")
    learning_rate = st.number_input(
        "Learning rate", min_value=0.0001, max_value=1.0,
        value=0.001, step=0.001, format="%.4f"
    )
    epochs = st.number_input("Epochs", min_value=1, max_value=200, value=10, step=1)
    batch_size = st.selectbox("Batch size", [32, 64, 128, 256, 512], index=2)
    hidden1 = st.selectbox("First hidden layer", [64, 128, 256], index=1)
    hidden2 = st.selectbox("Second hidden layer", [32, 64, 128], index=1)
    st.divider()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.write(f"**Compute device:** `{device}`")
    if device.type == "cuda":
        st.caption(torch.cuda.get_device_name(0))
    st.write("Upload a Kaggle-style MNIST `train.csv` with a label column and 784 pixel columns.")

@st.cache_data
def load_csv(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))

uploaded = st.file_uploader("Upload train.csv", type=["csv"])
if uploaded is None:
    st.info("Upload your **train.csv** file to begin. It should contain a digit label (0–9) and 784 pixel values for each image.")
    st.stop()

try:
    df = load_csv(uploaded.getvalue())
except Exception as exc:
    st.error(f"Could not read CSV: {exc}")
    st.stop()

if df.shape[1] < 785:
    st.error(f"Expected 785 columns (label + 784 pixels), but found {df.shape[1]}.")
    st.stop()

label_col = "label" if "label" in df.columns else df.columns[0]
labels = pd.to_numeric(df[label_col], errors="coerce")
pixels = df.drop(columns=[label_col]).apply(pd.to_numeric, errors="coerce")

if pixels.shape[1] != 784:
    st.error(f"Expected exactly 784 pixel columns after the label, found {pixels.shape[1]}.")
    st.stop()
if labels.isna().any() or pixels.isna().any().any():
    st.error("The CSV contains missing or non-numeric labels/pixel values.")
    st.stop()
if not np.all(labels.to_numpy() == np.floor(labels.to_numpy())) or not labels.isin(range(10)).all():
    st.error("Labels must be whole numbers from 0 to 9.")
    st.stop()

X = pixels.to_numpy(dtype=np.float32) / 255.0
Y = labels.to_numpy(dtype=np.int64)

if len(Y) < 2:
    st.error("Please upload at least two labeled images.")
    st.stop()

st.subheader("Dataset preview")
c1, c2, c3 = st.columns(3)
c1.metric("Images", f"{len(df):,}")
c2.metric("Pixel features", pixels.shape[1])
c3.metric("Digit classes", len(np.unique(Y)))
st.dataframe(df.head(), use_container_width=True)

# -------------------- PyTorch model --------------------
class DigitClassifier(nn.Module):
    def __init__(self, hidden_size_1=128, hidden_size_2=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(784, hidden_size_1),
            nn.ReLU(),
            nn.Linear(hidden_size_1, hidden_size_2),
            nn.ReLU(),
            nn.Linear(hidden_size_2, 10)
        )

    def forward(self, x):
        # Return logits; CrossEntropyLoss applies softmax internally.
        return self.network(x)


def evaluate(model, loader, criterion, target_device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(target_device)
            batch_y = batch_y.to(target_device)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            count = batch_y.size(0)
            total_loss += loss.item() * count
            total_correct += (logits.argmax(dim=1) == batch_y).sum().item()
            total_count += count
    return total_loss / total_count, total_correct / total_count


def train_model(x_train, y_train, x_val, y_val, config):
    torch.manual_seed(42)
    np.random.seed(42)

    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = TensorDataset(
        torch.from_numpy(x_train), torch.from_numpy(y_train)
    )
    val_dataset = TensorDataset(
        torch.from_numpy(x_val), torch.from_numpy(y_val)
    )
    train_loader = DataLoader(
        train_dataset, batch_size=config["batch_size"], shuffle=True,
        pin_memory=(target_device.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["batch_size"], shuffle=False,
        pin_memory=(target_device.type == "cuda")
    )

    model = DigitClassifier(config["hidden1"], config["hidden2"]).to(target_device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    history = {
        "epoch": [], "train_loss": [], "train_accuracy": [],
        "val_loss": [], "val_accuracy": []
    }

    progress = st.progress(0)
    status = st.empty()
    chart_area = st.empty()

    for epoch in range(config["epochs"]):
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_count = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(target_device, non_blocking=True)
            batch_y = batch_y.to(target_device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            count = batch_y.size(0)
            running_loss += loss.item() * count
            train_correct += (logits.argmax(dim=1) == batch_y).sum().item()
            train_count += count

        train_loss = running_loss / train_count
        train_accuracy = train_correct / train_count
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, target_device)

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        status.write(
            f"Epoch {epoch + 1}/{config['epochs']} · "
            f"train accuracy {train_accuracy:.2%} · validation accuracy {val_accuracy:.2%}"
        )
        chart_area.line_chart(
            pd.DataFrame(history).set_index("epoch")[["train_loss", "val_loss"]]
        )
        progress.progress((epoch + 1) / config["epochs"])

    return model, history, target_device


# Keep a trained model only for the current Streamlit session.
if "trained_model" not in st.session_state:
    st.session_state.trained_model = None

st.subheader("Train the PyTorch model")
st.write(
    f"Architecture: **784 → {hidden1} → {hidden2} → 10**  \n"
    "Optimizer: **Adam** · Loss: **CrossEntropyLoss** · Activation: **ReLU**"
)

if st.button("🚀 Train PyTorch model", type="primary", use_container_width=True):
    # Reproducible 80/20 random split, matching the original workflow.
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(Y))
    split_index = int(0.8 * len(Y))
    train_indices, val_indices = indices[:split_index], indices[split_index:]

    x_train = X[train_indices].astype(np.float32)
    y_train = Y[train_indices].astype(np.int64)
    x_val = X[val_indices].astype(np.float32)
    y_val = Y[val_indices].astype(np.int64)

    config = {
        "learning_rate": float(learning_rate),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "hidden1": int(hidden1),
        "hidden2": int(hidden2)
    }

    start_time = time.time()
    with st.spinner("Training PyTorch neural network..."):
        model, history, trained_device = train_model(
            x_train, y_train, x_val, y_val, config
        )

    st.session_state.trained_model = {
        "model": model,
        "history": history,
        "x_val": x_val,
        "y_val": y_val,
        "device": str(trained_device),
        "elapsed": time.time() - start_time,
        "config": config
    }
    st.success(f"Training completed in {time.time() - start_time:.1f} seconds.")

def _save_model_bytes(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    return buffer.getvalue()


# -------------------- Results and prediction --------------------
trained = st.session_state.trained_model
if trained is not None:
    history_df = pd.DataFrame(trained["history"])
    last = history_df.iloc[-1]

    st.subheader("Training results")
    a, b, c = st.columns(3)
    a.metric("Training accuracy", f"{last.train_accuracy:.2%}")
    b.metric("Validation accuracy", f"{last.val_accuracy:.2%}")
    c.metric("Validation loss", f"{last.val_loss:.4f}")
    st.caption(
        f"Training time: {trained['elapsed']:.1f} seconds · "
        f"Device: {trained['device']}"
    )

    left, right = st.columns(2)
    with left:
        st.write("Loss over epochs")
        st.line_chart(history_df.set_index("epoch")[["train_loss", "val_loss"]])
    with right:
        st.write("Accuracy over epochs")
        st.line_chart(history_df.set_index("epoch")[["train_accuracy", "val_accuracy"]])

    st.subheader("Test a validation image")
    val_x = trained["x_val"]
    val_y = trained["y_val"]
    image_index = st.slider("Validation image index", 0, len(val_y) - 1, 0)

    model = trained["model"]
    model.eval()
    input_tensor = torch.from_numpy(val_x[image_index:image_index + 1]).to(
        next(model.parameters()).device
    )
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
    predicted = int(np.argmax(probabilities))
    actual = int(val_y[image_index])

    image_col, result_col = st.columns([1, 2])
    with image_col:
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(val_x[image_index].reshape(28, 28), cmap="gray")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)
    with result_col:
        st.metric("Predicted digit", predicted)
        st.metric("Actual digit", actual)
        st.metric("Prediction", "Correct ✓" if predicted == actual else "Incorrect")
        st.write("Probability for each digit")
        st.bar_chart(
            pd.DataFrame(
                {"Probability": probabilities},
                index=[str(digit) for digit in range(10)]
            )
        )

    st.download_button(
        "⬇️ Download trained model (.pth)",
        data=_save_model_bytes(model),
        file_name="digit_classifier.pth",
        mime="application/octet-stream"
    )

st.divider()
st.caption("PyTorch · Fully connected neural network · ReLU · Adam · Cross-entropy loss")

