import pandas as pd
import matplotlib.pyplot as plt


class History:

    def __init__(self):
        self.data = []

    def record(self, epoch, question, answer, generated, reward, timesteps):
        self.data.append(
            {
                "epoch": epoch,
                "question": question,
                "answer": answer,
                "generated": generated,
                "reward": reward,
                "timesteps": timesteps
            }
        )

    @property
    def df(self):
        return pd.DataFrame(self.data)

    def plot_reward(self):
        grouped = self.df.groupby("epoch")
        mean_reward = grouped["reward"].mean()
        plt.plot(self.df["epoch"].unique(), mean_reward)
        plt.xlabel("epoch")
        plt.ylabel("E[reward]")
        plt.title("Rewards over epochs")
        plt.show()

    def save(self, f):
        self.df.to_csv(f)

    def __getitem__(self, item):
        return self.df.iloc[item]

if __name__ == "__main__":
    history = History()
    history.record(
        1,
        "What is Daan's age?",
        "22",
        "Daan is born in 2003, so his age is 22.",
        1,
        10
    )
    history.record(
        1,
        "What is Merlijn's age?",
        "22",
        "Merlijn is born in 2003, so his age is 22.",
        0,
        10
    )
    history.record(
        2,
        "What is Daan's age?",
        "23",
        "Daan is born in 2003, so his age is 22.",
        1,
        10
    )
    history.record(
        2,
        "What is Merlijn's age?",
        "23",
        "Merlijn is born in 2003, so his age is 23.",
        1,
        10
    )
    history.plot_reward()
    print(history[0])

