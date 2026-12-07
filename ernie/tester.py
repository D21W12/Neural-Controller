from torch.utils.data import DataLoader
from tqdm import tqdm

from .agent import DeepResearchAgent
from .controller import Controller
from .history import EpisodeHistory, ControllerHistory
from .train import Trainer


class Tester:

    def __init__(
            self,
            agent: DeepResearchAgent,
            controller: Controller,
            episode_save_path: str,
            controller_save_path: str,
    ):
        self.agent = agent
        self.controller = controller
        self.episode_history = EpisodeHistory()
        self.controller_history = ControllerHistory()
        self.episode_save_path = episode_save_path
        self.controller_save_path = controller_save_path

    def test(self, dataloader: DataLoader):
        self.controller.eval()

        for batch in tqdm(dataloader, total=len(dataloader)):
            for query, answer in zip(*batch):
                # Generate answer
                y, episode_actions_prob, episode_actions = self.agent.generate(query)

                # Extract answer
                predicted = Trainer.extract_answer(y)

                # Score answer
                f1 = Trainer.F1(predicted, answer)

                # Store data
                self.episode_history.record(
                    epoch=0,
                    question=query,
                    answer=answer,
                    generated=y,
                    reward=f1,
                    timesteps=len(episode_actions)
                )

                self.controller_history.record(
                    epoch=0,
                    question=query,
                    actions=episode_actions
                )

            # Intermediate saves so if crash, we don't lose all data
            self.episode_history.save(self.episode_save_path)
            self.controller_history.save(self.controller_save_path)
