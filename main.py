from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn, torch
import torch.nn as nn
from torchtext.data import get_tokenizer
from googletrans import Translator


classes = ['World', 'Sports', 'Business', 'Sci/Tech']


class CheckNews(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.emb = nn.Embedding(vocab_size, 64)
    self.lstm = nn.LSTM(64, 128, batch_first=True)
    self.lin = nn.Linear(128, 4)

  def forward(self, text):
    text = self.emb(text)
    _, (hid, _) = self.lstm(text)
    text = self.lin(hid[-1])
    return text

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab = torch.load('ag_vocab.pht')
tokenizer = get_tokenizer("basic_english")


def change_words(words):
  return [vocab[i] for i in tokenizer(words)]


model = CheckNews(len(vocab))
model.load_state_dict(torch.load("ag_model.pth", map_location=device))
model.to(device)
model.eval()


news_app = FastAPI()


class TextSchema(BaseModel):
    text: str

translator = Translator()


@news_app.post("/predict/")
async def predict(word: TextSchema):
    translate = await translator.translate(word.text, dest='en')
    translate_text = translate.text

    text_index = torch.tensor(change_words(translate_text), dtype=torch.int64).unsqueeze(0).to(device)

    with torch.no_grad():
        y_pred = model(text_index)
        pred = y_pred.argmax(dim=1).item()
        return {"pred": classes[pred]}


if __name__ == '__main__':
    uvicorn.run(news_app, host='127.0.0.1', port=8000)