from simglucose.patient.t1dpatient import Action
from simglucose.patient.t1dpatientNew_HR import Pat_Action
from simglucose.analysis.risk import risk_index, magni_risk_index
import numpy as np
import pandas as pd
import torch
from datetime import timedelta
import logging
import joblib
from collections import namedtuple
from simglucose.simulation.rendering import Viewer

"""
Original Simglucose simulators Environment
& some changes in __init__ by RL4BG:
removing risk_diff default and moving to platform 
"""

#Todo: announce CHO (hist) already here, not only in the simglucose_gym_env ?

try:
    from rllab.envs.base import Step
except ImportError:
    _Step = namedtuple("Step", ["observation", "reward", "done", "info"])

    def Step(observation, reward, done, **kwargs):
        """
        Convenience method creating a namedtuple with the results of the
        environment.step method.
        Put extra diagnostic info in the kwargs
        """
        return _Step(observation, reward, done, kwargs)

#minimum observation of the environment; rename in t1dpatientNew to avoide confusion
Observation = namedtuple('Observation', ['CGM'])

logger = logging.getLogger(__name__)


class T1DSimEnv(object):

    def __init__(self, patient, sensor, pump, scenario, sample_time=None, model=None, model_device=None, source_dir=None,
                 physical_activity=None):
        self.patient = patient
        self.state = self.patient.state  # caching for model usage
        #  TODO: make more general (todo comment already in RL4BG) done?
        norm_params_full = joblib.load('../simglucose/simglucose/params/adult_001_std_params.pkl'.format(source_dir))
        #norm_params_full = joblib.load(pkg_resources.resource_filename('simglucose', 'params/adult_001_std_params.pkl').format(source_dir))

        # the above PKL file defines mu and sigma for a 17D vector (13D ground truth state + CHO + BG + CGM + insulin)
        new_mask = [True for _ in range(13)] + [True, False, False, True]  # throwing out BG and CGM
        norm_params_new = {'mu': norm_params_full['mu'][new_mask],
                           'std': norm_params_full['sigma'][new_mask]}
        self.norm_params = norm_params_new
        self.sensor = sensor
        self.pump = pump
        self.scenario = scenario
        self.perm_sample_time = sample_time
        self.model = model
        self.model_device = model_device
        self.physical_activity = physical_activity
        self._reset()  # init state/observation histories

    @property
    def time(self):
        return self.scenario.start_time + timedelta(minutes=self.patient.t)

    def mini_step(self, insulin):
        """
        one Minute step: update the true patients state

        get CHO (and HR) from Scenario
        BG from the patient
        CGM from the Sensor

        :param insulin: amount of insulin given by the pump
        :type insulin:
        :return: CHO,  BG, CGM, (HR)
        :rtype:
        """

        #print(self.time) # 2022-01-02 05:54:00 minütlich

        # SCENARIO: Sport and Food
        if self.physical_activity==None:
            # variable name is confusing, this is the scenario action
            patient_action = self.scenario.get_action(self.time) # meal amount now
        else:
            patient_action = self.scenario.get_sce_action(self.time)  # meal amount and sport intensity
            HR=patient_action.sport
        CHO = patient_action.meal
        # PATIENT
        if self.physical_activity == None:
            patient_mdl_act = Action(insulin=insulin, CHO=CHO)
        else:
            patient_mdl_act = Pat_Action(insulin=insulin, CHO=CHO, HR=HR)
        # True Patient State update with the Meal-Glucose-Insulin-Model (this is what have to be done every minute)
        self.patient.step(patient_mdl_act) #
        BG = self.patient.observation.Gsub
        # SENSOR:
        CGM = self.sensor.measure(self.patient)

        if self.physical_activity == None:
            return CHO, BG, CGM
        else:
            return CHO, BG, CGM, HR

    def step(self, action, reward_fun, reward_fun_parameter):
        """
        5-min environment step:
        - insulin from the pump
        - call mini_step: get CHO (and HR) from Scenario, BG from the patient, CGM from the Sensor
        - Update environment Histories
        - Calculate reward

        :param action: current action of the Controller (basal, bolus) = insulin input recommended by the RL-Controller
        :type action: namedtuple with keys: basal, bolus
        :param reward_fun: Reward Function
        :param reward_fun_parameter:
        :return: Environment Step: observation, reward, done, kwargs (observation only cgm here)
        :rtype: Step
        """

        #print(self.time) #here begin of the five minutes

        CHO = 0.0 #only in the old (not working) code for self.model used
        insulin = 0.0 #
        BG = 0.0
        CGM = 0.0
        HR=0 #

        # PUMP: moved here from ministep (miriam)
        basal = self.pump.basal(action.basal)
        bolus = self.pump.bolus(action.bolus)
        insulin = basal + bolus

        # changed (Juli 2023) create scenario and get CHO and HR for the next 5 minutes
        CHO_new, sport = self.scenario.get_sce_action_per_step(self.time)

        if self.model is not None: # external prediction model is used
            # fixme: external prediction model might not work anymore
            # Calculate CHO/insulin
            for _ in range(int(self.sample_time)):

                patient_action = self.scenario.get_action(self.time)
                tmp_basal = self.pump.basal(action.basal)
                tmp_bolus = self.pump.bolus(action.bolus)
                tmp_insulin = tmp_basal + tmp_bolus
                tmp_CHO = patient_action.meal
                CHO += tmp_CHO / self.sample_time  # the sum is the average CHO intake per minute
                insulin += tmp_insulin / self.sample_time
                self.patient._t += 1  # copying mini-step of 1 minute
            # Make state
            state = np.concatenate([self.state, [CHO, insulin]])
            # standard scaling because there are no outliers.
            norm_state = ((state-self.norm_params['mu'])/self.norm_params['std']).reshape(1, -1)
            tensor_state = torch.from_numpy(norm_state).float().to(self.model_device)
            # feed through model
            with torch.no_grad():
                next_state_tensor = self.model(tensor_state)
                if self.model_device != 'cpu':
                    next_state_tensor = next_state_tensor.cpu()
                next_state_norm = next_state_tensor.numpy().reshape(-1)
            next_state = (next_state_norm*self.norm_params['std'][:13])+self.norm_params['mu'][:13] # fixme: does not work with physical activities
            self.state = next_state
            # calculate BG and CGM
            BG = self.state[12]/self.patient._params.Vg  # state[12] = subcutaneous glucose
            self.patient._state[12] = self.state[12]  # getting observation correct for CGM measurement
            CGM = self.sensor.measure(self.patient) # adding noise
        else:
            for _ in range(int(self.sample_time)):
                # for every minute do ministep
                # Compute moving average as the sample measurements
                # todo: would be nice if HR, CHO and CGM would only be updated every 5 minutes (done)
                if self.physical_activity == None:
                    tmp_CHO, tmp_BG, tmp_CGM = self.mini_step(insulin)
                    #CHO += tmp_CHO #/ self.sample_time - CHO should not be the moving average
                    BG += tmp_BG / self.sample_time
                    CGM += tmp_CGM / self.sample_time
                else:
                    tmp_CHO, tmp_BG, tmp_CGM, tmp_HR = self.mini_step(insulin)
                    #CHO += tmp_CHO #/ self.sample_time
                    BG += tmp_BG / self.sample_time
                    CGM += tmp_CGM / self.sample_time
                    # HR = tmp_HR # not needed
        # print(CHO) # todo: CHO and HR oben auskommentieren

        horizon = 1
        LBGI, HBGI, risk = risk_index([BG], horizon)
        magni_risk = magni_risk_index([BG])
        # Record current actual state
        self.CHO_hist.append(CHO_new)
        #self.announced_CHO_hist.append(announcedCHO) #updated in DeepSACT1DEnv
        self.insulin_hist.append(insulin)
        self.time_hist.append(self.time)
        self.BG_hist.append(BG)
        self.CGM_hist.append(CGM)
        self.risk_hist.append(risk)
        self.LBGI_hist.append(LBGI)
        self.HBGI_hist.append(HBGI)
        self.magni_risk_hist.append(magni_risk)
        if self.physical_activity is not None:
            self.HR_hist.append(sport)

        # Compute reward, and decide whether game is over
        # window_size = int(60 / self.sample_time)
        # BG_last_hour = self.CGM_hist[-window_size:]
        reward = reward_fun(bg_hist=self.BG_hist, cgm_hist=self.CGM_hist, insulin_hist=self.insulin_hist,
                            risk_hist=self.risk_hist, reward_fun_parameter=reward_fun_parameter) #diff. reward func. take different inputs
        done = BG < 40 or BG > 400  # this are not the done-parameters given in rlkit_run and used by SAC env

        obs = Observation(CGM=CGM) #todo: check if HR should be added here

        return Step(observation=obs,
                    reward=reward,
                    done=done,
                    sample_time=self.sample_time,
                    patient_name=self.patient.name,
                    meal=CHO,
                    patient_state=self.patient.state,
                    time=self.time,
                    bg=BG,
                    lbgi=LBGI,
                    hbgi=HBGI,
                    risk=risk,
                    magni_risk=magni_risk
                    )

    def _reset(self):
        """
        Reset (BG, CGM, risk, insulin....) histories
        :return:
        :rtype:
        """
        if self.perm_sample_time is None:
            self.sample_time = self.sensor.sample_time
        else:
            self.sample_time = self.perm_sample_time
        self.viewer = None

        BG = self.patient.observation.Gsub
        horizon = 1
        LBGI, HBGI, risk = risk_index([BG], horizon)
        magni_risk = magni_risk_index([BG])
        CGM = self.sensor.measure(self.patient)
        self.time_hist = [self.scenario.start_time]
        self.BG_hist = [BG]
        self.CGM_hist = [CGM]
        self.risk_hist = [risk]
        self.LBGI_hist = [LBGI]
        self.HBGI_hist = [HBGI]
        self.magni_risk_hist = [magni_risk]
        self.CHO_hist = [0]
        self.announced_CHO_hist = [0] #init
        self.insulin_hist = [0]
        #self.HR_hist = [60]# todo: set HR hist (OK); could be part of the patients observation like BG
        self.HR_hist = [60] #* len(self.risk_hist)

    def reset(self, sensor_seed_change=True, incr_day=0):
        """
        Reset Patient, Scenario, sensor, pump
        call histories reset
        :param sensor_seed_change:
        :type sensor_seed_change:
        :param incr_day:
        :type incr_day:
        :return: observation (CGM) , reward, done, info
        :rtype: Step
        """
        self.patient.reset()
        self.sensor.reset()
        if sensor_seed_change:
            self.sensor.seed = self.sensor.seed + 1
        self.pump.reset()
        self.scenario.reset()
        self.scenario.start_time = self.scenario.start_time + timedelta(days=incr_day)
        self._reset()
        CGM = self.sensor.measure(self.patient)
        obs = Observation(CGM=CGM) # basic observation

        return Step(observation=obs,
                    reward=0,
                    done=False,
                    sample_time=self.sample_time,
                    patient_name=self.patient.name,
                    meal=0,
                    patient_state=self.patient.state,
                    time=self.time,
                    bg=self.BG_hist[0],
                    # lbgi=self.LBGI_hist[0],
                    # hbgi=self.HBGI_hist[0],
                    risk=self.risk_hist[0])

    def render(self, close=False):
        if close:
            if self.viewer is not None:
                self.viewer.close()
                self.viewer = None
            return

        if self.viewer is None:
            self.viewer = Viewer(self.scenario.start_time, self.patient.name)

        self.viewer.render(self.show_history())

    def show_history(self):
        """
        :return: env histories
        :rtype:
        """

        df = pd.DataFrame()
        df['Time'] = pd.Series(self.time_hist)
        df['BG'] = pd.Series(self.BG_hist)
        df['CGM'] = pd.Series(self.CGM_hist)
        df['CHO'] = pd.Series(self.CHO_hist)
        #df['announced_CHO'] = pd.Series(self.announced_CHO_hist) #todo ???
        df['insulin'] = pd.Series(self.insulin_hist)
        df['LBGI'] = pd.Series(self.LBGI_hist)
        df['HBGI'] = pd.Series(self.HBGI_hist)
        df['Risk'] = pd.Series(self.risk_hist)
        df['Magni_Risk'] = pd.Series(self.magni_risk_hist)
        # df['Recommendations'] = # todo! Problem: num ist in sim_gym-env
        df = df.set_index('Time')
        #if self.HR_hist is not None: #todo
        try:
            self.HR_hist = pd.Series(self.HR_hist, index=df.index)
            df['HR'] = self.HR_hist
        except:
            pass
        return df
