"""
SAC based on pytorch version of https://github.com/haarnoja/sac

SAC2 based on https://github.com/rail-berkeley/rlkit/blob/master/rlkit/torch/sac/sac.py
"""

from collections import OrderedDict, namedtuple
import numpy as np
import torch
import torch.optim as optim
from torch import nn as nn

import rlkit.torch.pytorch_util as ptu
from rlkit.core.eval_util import create_stats_ordered_dict
from rlkit.torch.torch_rl_algorithm import TorchRLAlgorithm
from rlkit.torch.sac.policies import MakeDeterministic

from copy import deepcopy


# SAC with 3 Networks for state-value, Q-value and policy (due to Haarnoja 2018)
# currently used


class SoftActorCritic(TorchRLAlgorithm):

    def __init__(
            self,
            env,
            policy,
            qf,
            vf,
            bg_model_params=None,
            policy_lr=1e-3,
            qf_lr=1e-3,
            vf_lr=1e-3,
            policy_mean_reg_weight=1e-3,
            policy_std_reg_weight=1e-3,
            policy_pre_activation_weight=0.,
            optimizer_class=optim.Adam,
            weight_decay=0,
            loss_criterion=None,

            train_policy_with_reparameterization=True,
            soft_target_tau=1e-2,
            plotter=None,
            render_eval_paths=False,
            eval_deterministic=True,

            use_automatic_entropy_tuning=True,
            target_entropy=None,
            gradient_max_value=None,
            use_wandb=True,
            **kwargs
    ):
        '''
        Args:
            env (DeepSACT1DEnv): Environment used to evaluate.
            policy (): Policy Network
            qf (): Q Network
            vf (): Value Function Network
            policy_lr (): policy learning rate
            qf_lr (): q-function learning rate
            vf_lr (): value function learning rate
        '''
        if eval_deterministic:
            eval_policy = MakeDeterministic(policy)
        else:
            eval_policy = policy
        super().__init__(
            env=env,
            exploration_policy=policy,
            eval_policy=eval_policy,
            use_wandb=use_wandb,
            **kwargs
        )
        self.policy = policy
        self.qf = qf
        self.vf = vf
        self.train_policy_with_reparameterization = (
            train_policy_with_reparameterization
        )
        self.soft_target_tau = soft_target_tau
        self.policy_mean_reg_weight = policy_mean_reg_weight
        self.policy_std_reg_weight = policy_std_reg_weight
        self.policy_pre_activation_weight = policy_pre_activation_weight
        self.plotter = plotter
        self.render_eval_paths = render_eval_paths
        self.use_automatic_entropy_tuning = use_automatic_entropy_tuning
        if self.use_automatic_entropy_tuning:
            if target_entropy:
                self.target_entropy = target_entropy
            else:
                self.target_entropy = -np.prod(self.env.action_space.shape).item()  # heuristic value from Tuomas
            self.log_alpha = ptu.zeros(1, requires_grad=True, torch_device=self.device)
            self.alpha_optimizer = optimizer_class(
                [self.log_alpha],
                lr=policy_lr,
                weight_decay=weight_decay
            )

        self.target_vf = vf.copy()
        if loss_criterion is None:
            self.qf_criterion = nn.MSELoss()
            self.vf_criterion = nn.MSELoss()
        else:
            self.qf_criterion = loss_criterion()
            self.vf_criterion = loss_criterion()
        self.policy_optimizer = optimizer_class(
            self.policy.parameters(),
            lr=policy_lr,
            weight_decay=weight_decay
        )
        self.qf_optimizer = optimizer_class(
            self.qf.parameters(),
            lr=qf_lr,
            weight_decay=weight_decay
        )
        self.vf_optimizer = optimizer_class(
            self.vf.parameters(),
            lr=vf_lr,
            weight_decay=weight_decay
        )
        self.gradient_max_value = gradient_max_value

    def _do_training(self):

        # gets batch_size number of samples from the replay buffer, each sample consists of the state info, that is the
        # size of no. channels * no. samples in the observation space
        batch = self.get_batch()
        rewards = batch['rewards']
        terminals = batch['terminals']
        obs = batch['observations']
        actions = batch['actions']
        next_obs = batch['next_observations']

        # Idea on how to implement extra predictions into the model
        # obs = [t-4h|t+30m]
        # preds = glucose_prediction(obs[:t-4h])
        # obs = obs[:t-4h].append(preds)

        # Adding predictions for each observation of the batch
        q_pred = self.qf(obs, actions)
        v_pred = self.vf(obs)

        # Make sure policy accounts for squashing functions like tanh correctly!
        policy_outputs = self.policy(
                obs,
                reparameterize=self.train_policy_with_reparameterization,
                return_log_prob=True,
        )

        new_actions, policy_mean, policy_log_std, log_pi = policy_outputs[:4]
        if self.use_automatic_entropy_tuning:
            """
            Alpha Loss
            """
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            # alpha optimizer is already "connected" with alpha_loss, which means than when we make a step within it,
            # it updates the log_alpha value
            self.alpha_optimizer.step()
            alpha = self.log_alpha.exp()
        else:
            alpha = 1
            alpha_loss = 0

        """
        QF Loss
        """
        target_v_values = self.target_vf(next_obs)
        q_target = rewards + (1. - terminals) * self.discount * target_v_values
        qf_loss = self.qf_criterion(q_pred, q_target.detach())

        self.qf_optimizer.zero_grad()
        qf_loss.backward()
        if self.gradient_max_value is not None:
            nn.utils.clip_grad_value_(self.qf.parameters(), self.gradient_max_value)
        self.qf_optimizer.step()

        """
        VF Loss
        """
        q_new_actions = self.qf(obs, new_actions)
        v_target = q_new_actions - alpha*log_pi
        vf_loss = self.vf_criterion(v_pred, v_target.detach())

        self.vf_optimizer.zero_grad()
        vf_loss.backward()
        if self.gradient_max_value is not None:
            nn.utils.clip_grad_value_(self.vf.parameters(), self.gradient_max_value)
        self.vf_optimizer.step()

        """
        Policy Loss
        """
        if self.train_policy_with_reparameterization:
            policy_loss = (alpha*log_pi - q_new_actions).mean()
        else:
            log_policy_target = q_new_actions - v_pred
            policy_loss = (
                log_pi * (alpha*log_pi - log_policy_target).detach()
            ).mean()
        mean_reg_loss = self.policy_mean_reg_weight * (policy_mean**2).mean()
        std_reg_loss = self.policy_std_reg_weight * (policy_log_std**2).mean()
        pre_tanh_value = policy_outputs[-1]
        pre_activation_reg_loss = self.policy_pre_activation_weight * (
            (pre_tanh_value**2).sum(dim=1).mean()
        )
        policy_reg_loss = mean_reg_loss + std_reg_loss + pre_activation_reg_loss
        policy_loss = policy_loss + policy_reg_loss

        """
        Update networks
        """

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        if self.gradient_max_value is not None:
            nn.utils.clip_grad_value_(self.policy.parameters(), self.gradient_max_value)
        self.policy_optimizer.step()

        self._update_target_network()

        """
        Save some statistics for eval using just one batch.
        """
        if self.need_to_update_eval_statistics:
            self.need_to_update_eval_statistics = False
            self.eval_statistics['QF Loss'] = np.mean(ptu.get_numpy(qf_loss)) #average loss over the batch of training samples.
            self.eval_statistics['VF Loss'] = np.mean(ptu.get_numpy(vf_loss))
            self.eval_statistics['Policy Loss'] = np.mean(ptu.get_numpy(
                policy_loss
            ))
            self.eval_statistics.update(create_stats_ordered_dict(
                'Q Predictions',
                ptu.get_numpy(q_pred),
            ))
            self.eval_statistics.update(create_stats_ordered_dict(
                'V Predictions',
                ptu.get_numpy(v_pred),
            ))
            self.eval_statistics.update(create_stats_ordered_dict(
                'Log Pis',
                ptu.get_numpy(log_pi),
            ))
            self.eval_statistics.update(create_stats_ordered_dict(
                'Policy mu',
                ptu.get_numpy(policy_mean),
            ))
            self.eval_statistics.update(create_stats_ordered_dict(
                'Policy log std',
                ptu.get_numpy(policy_log_std),
            ))
            qf_grads = torch.tensor([], device=self.qf.device)
            for param in self.qf.parameters():
                try:
                    qf_grads = torch.cat((qf_grads, torch.abs(param.grad.data.flatten())))
                except:
                    pass  # seems to be a weird error on mld5 around layernorm
            self.eval_statistics['QF Gradient'] = qf_grads.mean().item()
            vf_grads = torch.tensor([], device=self.vf.device)
            for param in self.vf.parameters():
                try:
                    vf_grads = torch.cat((vf_grads, torch.abs(param.grad.data.flatten())))
                except:
                    pass  # seems to be a weird error on mld5 around layernorm
            self.eval_statistics['VF Gradient'] = vf_grads.mean().item()
            policy_grads = torch.tensor([], device=self.policy.device)
            for param in self.policy.parameters():
                try:
                    policy_grads = torch.cat((policy_grads, torch.abs(param.grad.data.flatten())))
                except:
                    pass  # seems to be a weird error on mld5 around layernorm
            self.eval_statistics['Policy Gradient'] = policy_grads.mean().item()
            grads = torch.cat((qf_grads, vf_grads, policy_grads))
            self.eval_statistics['Gradient'] = grads.mean().item()
            if self.use_automatic_entropy_tuning:
                self.eval_statistics['Alpha'] = alpha.item()
                self.eval_statistics['Alpha Loss'] = alpha_loss.item()

    @property
    def networks(self):
        return [
            self.policy,
            self.qf,
            self.vf,
            self.target_vf,
        ]

    def _update_target_network(self):
        ptu.soft_update_from_to(self.vf, self.target_vf, self.soft_target_tau)

    def get_epoch_snapshot(self, epoch):
        snapshot = super().get_epoch_snapshot(epoch)
        snapshot.update(
            qf=self.qf,
            policy=self.policy,
            vf=self.vf,
            target_vf=self.target_vf,
            qf_optim=self.qf_optimizer,
            vf_optim=self.vf_optimizer,
            policy_optim=self.policy_optimizer,
        )
        if self.use_automatic_entropy_tuning:
            snapshot.update(alpha=self.log_alpha,
                            alpha_optim=self.alpha_optimizer)
        return snapshot

#SAC without function approximation for v-value
# 2 independent Networks for Q value, one policy network (due to haarnoja 2019)
class SoftActorCritic2(TorchRLAlgorithm):
    def __init__(self, env, policy, qf1, qf2,
                target_qf1, target_qf2,
                 discount=0.99,
                 reward_scale=1.0,
                 policy_lr=1e-3, qf_lr=1e-3, vf_lr=1e-3,
                 policy_mean_reg_weight=1e-3, policy_std_reg_weight=1e-3, policy_pre_activation_weight=0.,
                 optimizer_class=optim.Adam,
                 weight_decay=0,
                 loss_criterion=None,
                 train_policy_with_reparameterization=False,
                 soft_target_tau=1e-2,
                 target_update_period=1,
                 plotter=None,
                 render_eval_paths=False,
                 eval_deterministic=True,
                 use_automatic_entropy_tuning=True,
                 target_entropy=None,
                 gradient_max_value=None,
                 use_wandb=True,
                 **kwargs):
        """
        Args:
            env (DeepSACT1DEnv): Environment used to evaluate.
            policy (): Policy Network
            qf (): Q Network
            vf (): Value Function Network
            policy_lr (): policy learning rate
            qf_lr (): q-function learning rate
            vf_lr (): value function learning rate

            policy_mean_reg_weight ():
            policy_std_reg_weight ():
            policy_pre_activation_weight ():
            optimizer_class ():
            weight_decay ():
            loss_criterion ():
            train_policy_with_reparameterization ():
            soft_target_tau ():
            plotter ():
            render_eval_paths ():
            eval_deterministic ():
            use_automatic_entropy_tuning ():
            target_entropy ():
            gradient_max_value ():
            **kwargs ():
        """
        if eval_deterministic:
            eval_policy = MakeDeterministic(policy)
        else:
            eval_policy = policy
        super().__init__(
            env=env,
            exploration_policy=policy,
            eval_policy=eval_policy,
            use_wandb=use_wandb,
            **kwargs
        )
        self.policy = policy
        self.qf1 = qf1
        self.qf2 = qf2
        self.target_qf1=deepcopy(target_qf1) # used deepcopy instead of simple copy
        self.target_qf2=deepcopy(target_qf2) # used deepcopy instead of simple copy
        self.soft_target_tau = soft_target_tau
        self.target_update_period = target_update_period
        self.train_policy_with_reparameterization = train_policy_with_reparameterization

        self.policy_mean_reg_weight = policy_mean_reg_weight
        self.policy_std_reg_weight = policy_std_reg_weight
        self.policy_pre_activation_weight = policy_pre_activation_weight
        self.plotter = plotter
        self.render_eval_paths = render_eval_paths
        self.use_automatic_entropy_tuning = use_automatic_entropy_tuning

        if self.use_automatic_entropy_tuning:
            if target_entropy is None:
                # Use heuristic value from SAC paper
                self.target_entropy = -np.prod(self.env.action_space.shape).item()  # heuristic value from Tuomas
            else:
                self.target_entropy = target_entropy
            self.log_alpha = ptu.zeros(1, requires_grad=True, torch_device=self.device)
            self.alpha_optimizer = optimizer_class(
                [self.log_alpha],
                lr=policy_lr,
                weight_decay=weight_decay
            )

        if loss_criterion is None:
            self.qf_criterion = nn.MSELoss()
            self.qf2_criterion = nn.MSELoss()
        else:
            self.qf1_criterion = loss_criterion()
            self.qf2_criterion = loss_criterion()

        self.policy_optimizer = optimizer_class(
            self.policy.parameters(),
            lr=policy_lr,
            weight_decay=weight_decay
        )
        self.qf1_optimizer = optimizer_class(
            self.qf1.parameters(),
            lr=qf_lr,
            weight_decay=weight_decay
        )
        self.qf2_optimizer = optimizer_class(
            self.qf2.parameters(),
            lr=qf_lr,
            weight_decay=weight_decay
        )
        self.gradient_max_value = gradient_max_value

        self.discount = discount
        self.reward_scale = reward_scale

        self._n_train_steps_total = 0
        #self._need_to_update_eval_statistics = True
        self.eval_statistics = OrderedDict()


    def _do_training(self):
        """
        update in train call (SAC specific): perform one gradient step.
        :
        """
        # gets batch_size number of samples from the replay buffer, each sample consists of the state info, that is the
        # size of no. channels * no. samples in the observation space
        batch = self.get_batch()

        rewards = batch['rewards']
        terminals = batch['terminals']
        obs = batch['observations']
        actions = batch['actions']
        next_obs = batch['next_observations']

        # Idea on how to implement extra predictions into the model ... (siehe oben)
        """
        Alpha Loss and policy loss
        """
        # Make sure policy accounts for squashing functions like tanh correctly!
        policy_outputs = self.policy(
            obs,
            reparameterize=self.train_policy_with_reparameterization,
            return_log_prob=True,
        )
        new_obs_actions, policy_mean, policy_log_std, log_pi = policy_outputs[:4] #SAC
        #new_obs_actions, log_pi = dist.rsample_and_logprob() #rlkit SAC2
        log_pi = log_pi.unsqueeze(-1) #?

        if self.use_automatic_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            #self.alpha_optimizer.zero_grad()
            #alpha_loss.backward()
            # alpha optimizer is already "connected" with alpha_loss, which means than when we make a step within it,
            # it updates the log_alpha value
            #self.alpha_optimizer.step()
            alpha = self.log_alpha.exp()
        else:
            alpha = 1
            alpha_loss = 0

        q_new_actions = torch.min(
            self.qf1(obs, new_obs_actions),
            self.qf2(obs, new_obs_actions),
        )

        policy_loss = (alpha * log_pi - q_new_actions).mean()

        #mean_reg_loss = self.policy_mean_reg_weight * (policy_mean**2).mean()
        #std_reg_loss = self.policy_std_reg_weight * (policy_log_std**2).mean()
        #pre_tanh_value = policy_outputs[-1]
        #pre_activation_reg_loss = self.policy_pre_activation_weight * (
        #    (pre_tanh_value**2).sum(dim=1).mean()
        #)
        #policy_reg_loss = mean_reg_loss + std_reg_loss + pre_activation_reg_loss
        #policy_loss = policy_loss + policy_reg_loss

        #self.policy_optimizer.zero_grad()
        #policy_loss.backward()
        # if self.gradient_max_value is not None:
        #    nn.utils.clip_grad_value_(self.policy.parameters(), self.gradient_max_value)   #old
        #self.policy_optimizer.step()

        """
        QF Loss
        """
        # Adding predictions for each observation of the batch
        q1_pred = self.qf1(obs, actions) # forward pass
        q2_pred = self.qf2(obs, actions)
        next_dist = self.policy(next_obs,reparameterize=self.train_policy_with_reparameterization, return_log_prob=True,) #new policy outputs
        new_next_actions, new_policy_mean, new_policy_log_std, new_log_pi = next_dist[:4] #old?
        #new_next_actions, new_log_pi = next_dist.rsample_and_logprob()
        new_log_pi = new_log_pi.unsqueeze(-1)  #???


        target_q_values = torch.min( #name is confusing, this is more the target v value
            self.target_qf1(next_obs, new_next_actions),
            self.target_qf2(next_obs, new_next_actions),
        ) - alpha * new_log_pi

        q_target = self.reward_scale * rewards + (1. - terminals) * self.discount * target_q_values
        qf1_loss = self.qf1_criterion(q1_pred, q_target.detach())
        qf2_loss = self.qf2_criterion(q2_pred, q_target.detach())

        """
        Update networks
        """
        if self.use_automatic_entropy_tuning:
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

        # perform gradient clipping
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        if self.gradient_max_value is not None:
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.gradient_max_value)
        self.policy_optimizer.step()

        self.qf1_optimizer.zero_grad()
        qf1_loss.backward()
        if self.gradient_max_value is not None:
            nn.utils.clip_grad_norm_(self.qf1.parameters(), self.gradient_max_value)

        self.qf1_optimizer.step()

        self.qf2_optimizer.zero_grad()
        qf2_loss.backward()
        if self.gradient_max_value is not None:
            nn.utils.clip_grad_norm_(self.qf2.parameters(), self.gradient_max_value)
        self.qf2_optimizer.step()

        # self._n_train_steps_total += 1

        self.try_update_target_networks()

        """
        Save some statistics for eval (using just one batch.)
        """
        if self.need_to_update_eval_statistics:
            self.need_to_update_eval_statistics = False
            self.eval_statistics['QF1 Loss'] = np.mean(ptu.get_numpy(qf1_loss))
            self.eval_statistics['QF2 Loss'] = np.mean(ptu.get_numpy(qf2_loss))
            self.eval_statistics['Policy Loss'] = np.mean(ptu.get_numpy(
                policy_loss
            ))
            self.eval_statistics.update(create_stats_ordered_dict(
                'Q1 Predictions',
                ptu.get_numpy(q1_pred),
            ))
            self.eval_statistics.update(create_stats_ordered_dict(
                'Q2 Predictions',
                ptu.get_numpy(q2_pred),
            ))
            self.eval_statistics.update(create_stats_ordered_dict(
                'Q Targets',
                ptu.get_numpy(q_target),
            ))
            self.eval_statistics.update(create_stats_ordered_dict(
                'Log Pis',
                ptu.get_numpy(log_pi),
            ))
            self.eval_statistics.update(create_stats_ordered_dict(
                'Policy mu',
                ptu.get_numpy(policy_mean),
            ))
            self.eval_statistics.update(create_stats_ordered_dict(
                'Policy log std',
                ptu.get_numpy(policy_log_std),
            ))

            qf1_grads = torch.tensor([], device=self.qf1.device)
            for param in self.qf1.parameters():
                try:
                    qf1_grads = torch.cat((qf1_grads, torch.abs(param.grad.data.flatten())))
                except:
                    pass  # seems to be a weird error on mld5 around layernorm
            self.eval_statistics['QF1 Gradient'] = qf1_grads.mean().item()

            qf2_grads = torch.tensor([], device=self.qf2.device)
            for param in self.qf2.parameters():
                try:
                    qf2_grads = torch.cat((qf2_grads, torch.abs(param.grad.data.flatten())))
                except:
                    pass  # seems to be a weird error on mld5 around layernorm
            self.eval_statistics['QF2 Gradient'] = qf2_grads.mean().item()

            policy_grads = torch.tensor([], device=self.policy.device)
            for param in self.policy.parameters():
                try:
                    policy_grads = torch.cat((policy_grads, torch.abs(param.grad.data.flatten())))
                except:
                    pass  # seems to be a weird error on mld5 around layernorm
            self.eval_statistics['Policy Gradient'] = policy_grads.mean().item()

            grads = torch.cat((qf1_grads, qf2_grads, policy_grads))
            self.eval_statistics['Gradient'] = grads.mean().item()
            if self.use_automatic_entropy_tuning:
                self.eval_statistics['Alpha'] = alpha.item()
                self.eval_statistics['Alpha Loss'] = alpha_loss.item()

    def try_update_target_networks(self):
        if self._n_train_steps_total % self.target_update_period == 0:
            self.update_target_networks()

    def update_target_networks(self):
        ptu.soft_update_from_to(
            self.qf1, self.target_qf1, self.soft_target_tau
        )
        ptu.soft_update_from_to(
            self.qf2, self.target_qf2, self.soft_target_tau
        )

    def get_diagnostics(self):
        stats = super().get_diagnostics()
        stats.update(self.eval_statistics)
        return stats

    def end_epoch(self, epoch):
        self._need_to_update_eval_statistics = True

    @property
    def networks(self):
        return [
            self.policy,
            self.qf1,
            self.qf2,
            self.target_qf1,
            self.target_qf2,
        ]

    @property
    def optimizers(self):
        return [
            self.alpha_optimizer,
            self.qf1_optimizer,
            self.qf2_optimizer,
            self.policy_optimizer,
        ]

    def get_snapshot(self):
        return dict(
            policy=self.policy,
            qf1=self.qf1,
            qf2=self.qf2,
            target_qf1=self.target_qf1,
            target_qf2=self.target_qf2,
        )
    def get_epoch_snapshot(self, epoch):
        snapshot = super().get_epoch_snapshot(epoch)
        snapshot.update(
            qf1=self.qf1,
            policy=self.policy,
            qf2=self.qf2,
            target_qf1=self.target_qf1,
            target_qf2=self.target_qf2,
            qf1_optim=self.qf1_optimizer,
            qf2_optim=self.qf2_optimizer,
            policy_optim=self.policy_optimizer,
        )
        if self.use_automatic_entropy_tuning:
            snapshot.update(alpha=self.log_alpha,
                            alpha_optim=self.alpha_optimizer)
        return snapshot




