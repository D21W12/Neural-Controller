from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

class HotpotQADataset(Dataset):

    def __init__(self, n: int | None = None, split: str = "train"):
        self.X, self.y = self.load_data(n, split)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

    @classmethod
    def load_data(cls, n: int | None = None, split: str = "train"):
        data = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split=split)
        if n is None: n = data.shape[0]
        X = data["question"][:n]
        y = data["answer"][:n]
        return X, y


if __name__ == "__main__":
    data = HotpotQADataset()
    loader = DataLoader(data, batch_size=16)
    for batch in loader:
        for query, answer in zip(*batch):
            print(query, answer)
        break
