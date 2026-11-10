"""Bounded numeric contextual-bandit memory; no labels or model tensors live here."""
from math import isfinite

import torch
import torch.nn.functional as F


class ExperienceMemory:
    """FIFO CPU records with deterministic cosine retrieval and safe snapshots."""

    def __init__(self, capacity=8192):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError('capacity must be a positive integer')
        self.capacity = capacity
        self.reset()

    def __len__(self):
        return self._actions.numel()

    def reset(self):
        self._states = torch.empty(0, 0, dtype=torch.float32)
        self._actions = torch.empty(0, dtype=torch.long)
        self._rewards = torch.empty(0, dtype=torch.float32)

    @staticmethod
    def _records(states, actions, rewards):
        try:
            states = torch.as_tensor(states).detach().to(device='cpu', dtype=torch.float32)
            raw_actions = torch.as_tensor(actions).detach().to(device='cpu')
            rewards = torch.as_tensor(rewards).detach().to(device='cpu', dtype=torch.float32)
        except (TypeError, RuntimeError, ValueError) as error:
            raise ValueError('experiences must contain only numeric values') from error
        if states.ndim == 1:
            states = states.unsqueeze(0)
        if states.ndim != 2 or states.shape[1] == 0 or not torch.isfinite(states).all():
            raise ValueError('states must be finite vectors with one row per experience')
        if raw_actions.is_complex() or raw_actions.dtype == torch.bool:
            raise ValueError('actions must be nonnegative integers')
        raw_actions = raw_actions.reshape(-1)
        if (not torch.isfinite(raw_actions).all() or (raw_actions < 0).any()
                or (raw_actions >= torch.iinfo(torch.long).max).any()):
            raise ValueError('actions must be nonnegative representable integers')
        actions = raw_actions.to(torch.long)
        if not torch.equal(raw_actions, actions.to(raw_actions.dtype)):
            raise ValueError('actions must be nonnegative integers')
        rewards = rewards.reshape(-1)
        if (states.shape[0] != actions.numel() or actions.numel() != rewards.numel()
                or not torch.isfinite(rewards).all()):
            raise ValueError('states, actions and finite rewards must have matching lengths')
        return states.contiguous().clone(), actions.contiguous().clone(), rewards.contiguous().clone()

    @torch.no_grad()
    def add(self, state, action, reward):
        """Append a canonical observed vector, chosen code index and scalar reward.

        Batched rows are accepted. Validation completes before any memory mutation.
        """
        states, actions, rewards = self._records(state, action, reward)
        if len(self) and states.shape[1] != self._states.shape[1]:
            raise ValueError('state dimension does not match existing memory')
        if not actions.numel():
            return
        if len(self):
            states = torch.cat((self._states, states), dim=0)
            actions = torch.cat((self._actions, actions))
            rewards = torch.cat((self._rewards, rewards))
        self._states = states[-self.capacity:].clone()
        self._actions = actions[-self.capacity:].clone()
        self._rewards = rewards[-self.capacity:].clone()

    @torch.no_grad()
    def query(self, states, *, neighbors=8, min_similarity=.8, include_states=True):
        """Return nearest numeric records, with an explicit similarity-valid mask.

        Equal cosine scores preserve FIFO order. At most 128 query rows are
        compared at once, bounding temporary memory independently of sequence size.
        Returned values are copies; modifying them cannot alter stored experience.
        """
        if isinstance(neighbors, bool) or not isinstance(neighbors, int) or neighbors <= 0:
            raise ValueError('neighbors must be a positive integer')
        if not isfinite(min_similarity) or not -1 <= min_similarity <= 1:
            raise ValueError('min_similarity must be finite and between -1 and 1')
        states = torch.as_tensor(states).detach().to(device='cpu', dtype=torch.float32)
        if states.ndim == 1:
            states = states.unsqueeze(0)
        if states.ndim != 2 or states.shape[1] == 0 or not torch.isfinite(states).all():
            raise ValueError('query states must be finite vectors')
        if len(self) and states.shape[1] != self._states.shape[1]:
            raise ValueError('query state dimension does not match memory')
        count = min(neighbors, len(self))
        if count == 0 or states.shape[0] == 0:
            shape = (states.shape[0], count)
            result = dict(actions=torch.empty(shape, dtype=torch.long),
                        rewards=torch.empty(shape), similarities=torch.empty(shape),
                        valid=torch.zeros(shape, dtype=torch.bool))
            if include_states:
                result['states'] = torch.empty(*shape, states.shape[1])
            return result
        bank = F.normalize(self._states, dim=1)
        positions, similarities = [], []
        for batch in states.split(128):
            similarity = (F.normalize(batch, dim=1) @ bank.t()).clamp(-1., 1.)
            position = torch.argsort(similarity, dim=1, descending=True, stable=True)[:, :count]
            positions.append(position)
            similarities.append(similarity.gather(1, position))
        positions = torch.cat(positions)
        similarities = torch.cat(similarities)
        result = dict(actions=self._actions[positions].clone(),
                    rewards=self._rewards[positions].clone(), similarities=similarities,
                    valid=similarities >= min_similarity)
        if include_states:
            result['states'] = self._states[positions].clone()
        return result

    def state_dict(self):
        return dict(format_version=1, capacity=self.capacity,
                    states=self._states.clone(), actions=self._actions.clone(),
                    rewards=self._rewards.clone())

    @torch.no_grad()
    def load_state_dict(self, state):
        """Atomically restore a compatible snapshot without accepting arbitrary objects."""
        if (not isinstance(state, dict) or state.get('format_version') != 1
                or state.get('capacity') != self.capacity):
            raise ValueError('unsupported memory format or incompatible capacity')
        for name in ('states', 'actions', 'rewards'):
            if not isinstance(state.get(name), torch.Tensor):
                raise ValueError('memory snapshots must contain numeric tensors')
        if state['states'].shape == (0, 0):
            if state['actions'].shape != (0,) or state['rewards'].shape != (0,):
                raise ValueError('invalid empty memory snapshot')
            self.reset()
            return
        states, actions, rewards = self._records(state['states'], state['actions'], state['rewards'])
        if actions.numel() > self.capacity:
            raise ValueError('memory snapshot exceeds configured capacity')
        self._states, self._actions, self._rewards = states, actions, rewards
