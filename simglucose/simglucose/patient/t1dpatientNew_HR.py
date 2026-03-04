from simglucose.patient.base import Patient
import numpy as np
from scipy.integrate import ode, solve_ivp
import pandas as pd
from collections import namedtuple
from typing import NamedTuple
import logging

# only for testing and debugging:
from simglucose.simulation.hr_scenario_gen import RandomBalancedScenarioSport
import random

logger = logging.getLogger(__name__)



# maybe call it Env_Action
class Pat_Action(NamedTuple):  # This plays nicer with serialization
    CHO: float
    insulin: float
    HR: float


Observation = namedtuple("observation", ['Gsub'])  # HR does not have to be part of the patient observation, as it can be directly given from the HR


class T1DPatientNewSport(Patient):
    SAMPLE_TIME = 1  # min
    EAT_RATE = 5  # g/min CHO

    def __init__(self,
                 params,
                 init_state=None,
                 random_init_bg=False,
                 seed=None,
                 t0=0
                 #,physical_activity=None
                 ):
        '''
        T1DPatient constructor.
        calls reset
        Inputs:
            - params: a pandas sequence (from patient_para_file)
            - init_state: customized initial state.
              If not specified, load the default initial state in
              params.iloc[2:18]
            - t0: simulation start time, it is 0 by default
        '''
        self._params = params
        self._init_state = init_state
        self.random_init_bg = random_init_bg
        self._seed = seed
        self.t0 = t0
        self._t = self.t0 #new
        #self.physical_activity=physical_activity
        self.reset()

    @classmethod
    def withID(cls, patient_id, patient_para_file, **kwargs):
        '''
        Construct patient by patient_id
        id are integers from 1 to 30.
        1  - 10: adolescent#001 - adolescent#010
        11 - 20: adult#001 - adult#001
        21 - 30: child#001 - child#010
        '''
        patient_params = pd.read_csv(patient_para_file)
        params = patient_params.iloc[patient_id - 1, :]
        return cls(params, **kwargs)

    @classmethod
    def withName(cls, name, patient_para_file, **kwargs):
        '''
        Construct patient by name.
        Names can be
            adolescent#001 - adolescent#010
            adult#001 - adult#001
            child#001 - child#010
        '''
        patient_params = pd.read_csv(patient_para_file)
        params = patient_params.loc[patient_params.Name == name].squeeze()
        return cls(params, **kwargs)

    @property
    def state(self):
        return self._state #instead of odesolver

    @property
    def t(self):
        return self._t #instead of odesolver

    @property
    def sample_time(self):
        return self.SAMPLE_TIME

    def step(self, pat_action):
        """
        updates the patients true state with
        calling the Meal-Glucose-Insulin-Model (with physical activities)

        :param pat_action:
        :type pat_action: dict with CHO, insulin and HR
        :return: no return
        :rtype:
        """

        # Convert announcing meal to the meal amount to eat at the moment
        to_eat = self._announce_meal(pat_action.CHO)
        pat_action = pat_action._replace(CHO=to_eat)

        # Detect eating or not and update last digestion amount
        if pat_action.CHO > 0 and self._last_pat_action.CHO <= 0:
            logger.info('t = {}, patient starts eating ...'.format(self.t))
            self._last_Qsto = self.state[0] + self.state[1]
            self._last_foodtaken = 0
            self.is_eating = True

        if to_eat > 0:
            # print(action.CHO)
            logger.debug('t = {}, patient eats {} g'.format(
                self.t, pat_action.CHO))

        if self.is_eating:
            self._last_foodtaken += pat_action.CHO  # g

        # Detect eating ended
        if pat_action.CHO <= 0 and self._last_pat_action.CHO > 0:
            logger.info('t = {}, Patient finishes eating!'.format(self.t))
            self.is_eating = False

        # Detect sport or not and update last digestion amount
        if pat_action.HR > 60 and self._last_pat_action.HR <= 60:
            logger.info('t = {}, patient starts sport ...'.format(self.t))
            self.is_active = True                                               # todo: is variable needed? for what?

        if pat_action.HR > 60:
            # print(pat_action.60)
            logger.debug('t = {}, patient is active {} g'.format(self.t, pat_action.HR))


        # Detect sport ended
        if pat_action.HR <= 60 and self._last_pat_action.HR > 60:
            logger.info('t = {}, Patient finishes sport!'.format(self.t))
            self.is_active = False


        # Update last input
        self._last_pat_action = pat_action

        # ODE solver --- replaced
        # print('Current simulation time: {}'.format(self.t))
        # print(self._last_Qsto)

        sol = solve_ivp(fun=lambda time, state: self.model(time, state, pat_action, self._params,
                                                           self._last_Qsto, self._last_foodtaken),
                        t_span=(self.t, self.t+self.sample_time),
                        y0=self.state,
                        method='LSODA',
                        rtol=10)
        self._state = np.array(sol.y[:, -1], dtype=float)
        self._t = sol.t[-1]
        self.sol = sol
        if not sol.success:
            raise ValueError('Integrator Failed')

    @staticmethod
    def model(t, x, pat_action, params, last_Qsto, last_foodtaken):
        """
        Meal-Glucose-Insulin-Model (Dalla Man, Breton)
        :param t: time
        :param x: state: attribute vector (explanation below)
        :param pat_action: patients action e.g. cho intake, insulin AND HR
        :param params: patients dependent values e.g. body weight, ...
        :type params: a pandas sequence
        :param last_Qsto:
        :type last_Qsto:
        :param last_foodtaken:
        :type last_foodtaken:
        :return: dxdt vector
        :rtype:
        """
        # finding state labels
        # x_0: stomach solid                                    Q_sto1
        # x_1: stomach liquid                                   Q_sto2
        # x_2: gut                                              Q_gut
        # x_3: plasma glucose                                   G_p
        # x_4: tissue glucose                                   G_t
        # x_5: plasma insulin                                   I_p
        # x_6: insulin action on glucose utilization,           X(t)
        # x_7: insulin action on glucose production, I'(t)      I_1  ???
        # x_8: delayed insulin action on liver, X^L             I_d
        # x_9: liver insulin                                    I_l
        # x_10: subcutaneous insulin compartment 1,             I_sc1
        # x_11: subcutaneous insulin compartment 2,             I_sc2
        # x_12: subcutaneous glucose
        # (the blood glucose level that is measured by the CGM)

        #Physical activities
        # x_13: delayed version of the overbasal HR signal      Y(t) # Model A and C
        # x_14:                                                 Z(t) # Model A and C
        #( x_15:                                                 W(t)) # only for Model C

        #if self.physical_activity is not None:
        dxdt = np.zeros(16) #13 original, 15 for Model A (or 16 with W=0 does not change), 16 for Model C
        #else:
        #    dxdt = np.zeros(13)


        hr=pat_action.HR
        d = pat_action.CHO * 1000  # g -> mg


        insulin = pat_action.insulin * 6000 / params.BW  # U/min -> pmol/kg/min
        basal = params.u2ss * params.BW / 6000  # U/min


        # GLUCOSE RATE OF APPEARENCE
        # Glucose in the stomach
        qsto = x[0] + x[1]
        Dbar = last_Qsto + last_foodtaken

        # Stomach solid
        dxdt[0] = -params.kmax * x[0] + d

        if Dbar > 0:
            aa = 5 / 2 / (1 - params.b) / Dbar
            cc = 5 / 2 / params.d / Dbar
            kgut = params.kmin + (params.kmax - params.kmin) / 2 * (
                np.tanh(aa * (qsto - params.b * Dbar)) -
                np.tanh(cc * (qsto - params.d * Dbar)) + 2)
        else:
            kgut = params.kmax

        # stomach liquid
        dxdt[1] = params.kmax * x[0] - x[1] * kgut      #Q

        # intestine
        dxdt[2] = kgut * x[1] - params.kabs * x[2]

        # Rate of appearance
        Rat = params.f * params.kabs * x[2] / params.BW

        # (Endogenous) Glucose Production
        EGPt = params.kp1 - params.kp2 * x[3] - params.kp3 * x[8]

        # Glucose Utilization
        Uiit = params.Fsnc

        Vmt = params.Vm0 + params.Vmx * x[6]
        Kmt = params.Km0

        # TODO: ADD PHYSICAL ACTIVITIES
        # for that first add HR (heart rate) to the observation
        HRb=60 #or 70
        alpha=3e-4
        beta=0.01
        gamma=1e-7 # model C
        a=0.1
        T_HR=5
        Tin=1
        Tex=600
        n=4

        #Uidt = Vmt * x[4] / (Kmt + x[4])  #old, without physical activities

        # Model A
        Uidt = ((params.Vm0 * (1 + beta * x[13]) + params.Vmx * (1 + alpha * x[14]) * (
                x[6] + params.Ib) - params.Vmx * params.Ib) / (
                params.Km0 + x[4])) * x[4]
        # Model C
        # Uidt = ((params.Vm0 * (1 + beta * x[13]) + params.Vmx * (1 + alpha * x[14] * x[15]) * (
        #x[6] + params.Ib) - params.Vmx * params.Ib) / (
        #        params.Km0 * (1 - gamma * x[15] * x[14] * (x[6] + params.Ib)) + x[4])) *x[4]


        f=((x[13]/(a*HRb))**n)/((1+(x[13]/(a*HRb)))**n)  #f(Y)
        dxdt[13]=-1/T_HR *(x[13]-(hr-HRb))  #Y
        dxdt[14]=-(f/Tin+1/Tex)*x[14]+f #Z

        dxdt[15] = 0  # W-punkt - not implemented, Model C


        # (Glucose) renal excretion
        if x[3] > params.ke2:
            Et = params.ke1 * (x[3] - params.ke2)
        else:
            Et = 0

        # GLUCOSE SUBSYSTEM
        # glucose kinetics
        # plus dextrose IV injection input u[2] if needed
        dxdt[3] = max(EGPt, 0) + Rat - Uiit - Et - \
            params.k1 * x[3] + params.k2 * x[4]
        dxdt[3] = (x[3] >= 0) * dxdt[3]

        dxdt[4] = -Uidt + params.k1 * x[3] - params.k2 * x[4]
        dxdt[4] = (x[4] >= 0) * dxdt[4]

        # (SUBCUTANEOUS) INSULIN KINETICS
        dxdt[5] = -(params.m2 + params.m4) * x[5] + params.m1 * x[9] + params.ka1 * \
            x[10] + params.ka2 * x[11]  # plus insulin IV injection u[3] if needed
        It = x[5] / params.Vi
        dxdt[5] = (x[5] >= 0) * dxdt[5]

        # insulin action on glucose utilization
        dxdt[6] = -params.p2u * x[6] + params.p2u * (It - params.Ib)

        # insulin action on production
        dxdt[7] = -params.ki * (x[7] - It)

        dxdt[8] = -params.ki * (x[8] - x[7])

        # insulin in the liver (pmol/kg)
        dxdt[9] = -(params.m1 + params.m30) * x[9] + params.m2 * x[5]
        dxdt[9] = (x[9] >= 0) * dxdt[9]

        # subcutaneous insulin kinetics
        dxdt[10] = insulin - (params.ka1 + params.kd) * x[10]
        dxdt[10] = (x[10] >= 0) * dxdt[10]

        dxdt[11] = params.kd * x[10] - params.ka2 * x[11]
        dxdt[11] = (x[11] >= 0) * dxdt[11]

        # subcutaneous glucose
        dxdt[12] = (-params.ksc * x[12] + params.ksc * x[3])
        dxdt[12] = (x[12] >= 0) * dxdt[12]

        if pat_action.insulin > basal:
            logger.debug('t = {}, injecting insulin: {}'.format(
                t, pat_action.insulin))

        return dxdt

    @property
    def observation(self):
        '''
        return the observation from patient
        that ise subcutaneous glucose level and heart rate
        '''
        GM = self.state[12]  # subcutaneous glucose (mg/kg)
        Gsub = GM / self._params.Vg
        observation = Observation(Gsub=Gsub) # add HR? not needed as HR is given by the Scenario directly
        return observation

    def _announce_meal(self, meal):
        '''
        patient announces meal.
        The announced meal will be added to self.planned_meal
        The meal is consumed in self.EAT_RATE
        The function will return the amount to eat at current time
        '''
        self.planned_meal += meal
        if self.planned_meal > 0:
            to_eat = min(self.EAT_RATE, self.planned_meal)
            self.planned_meal -= to_eat
            self.planned_meal = max(0, self.planned_meal)
        else:
            to_eat = 0
        return to_eat

    @property
    def seed(self):
        return self._seed

    @seed.setter
    def seed(self, seed):
        self._seed = seed
        self.reset()

    def reset(self):
        '''
        Reset the patient true state to default intial state (from the csv params file)
        randomize the glucose related state values
        '''

        if self._init_state is None:
            # initilize the state with x_1 to x_13 from the patients param file
            # for sports/hr: to initialize Y, Z and W o the Breton Model with Physical activity add three 0
            #if  self.physical_activity is not None:
            self.init_state = np.append(self._params.iloc[2:15], np.array([0,0,0]))
            #else:
            #    self.init_state = self._params.iloc[2:15]
        else:
            self.init_state = self._init_state
        self.random_state = np.random.RandomState(self.seed)
        if self.random_init_bg:
            # Only randomize glucose related states, x4, x5, and x13
            mean = [
                1.0 * self.init_state[3], 1.0 * self.init_state[4],
                1.0 * self.init_state[12]
            ]
            cov = np.diag([
                0.1 * self.init_state[3], 0.1 * self.init_state[4],
                0.1 * self.init_state[12]
            ])
            bg_init = self.random_state.multivariate_normal(mean, cov)
            self.init_state[3] = 1.0 * bg_init[0]
            self.init_state[4] = 1.0 * bg_init[1]
            self.init_state[12] = 1.0 * bg_init[2]

        self._last_Qsto = self.init_state[0] + self.init_state[1]
        self._last_foodtaken = 0
        self.name = self._params.Name

        self._t = self.t0 # instead of odesolver
        self._state = self.init_state # instead of odesolver

        self._last_pat_action = Pat_Action(CHO=0, insulin=0, HR=60)
        self.is_eating = False
        self.is_active=False
        self.planned_meal = 0



if __name__ == '__main__':
    logger.setLevel(logging.INFO)
    # create console handler and set level to debug
    ch = logging.StreamHandler()
    # ch.setLevel(logging.DEBUG)
    ch.setLevel(logging.INFO)
    # create formatter
    formatter = logging.Formatter('%(name)s: %(levelname)s: %(message)s')
    # add formatter to ch
    ch.setFormatter(formatter)
    # add ch to logger
    logger.addHandler(ch)

    patient_para_file = '/home/chlumsky/artificial-pancreas/simglucose/simglucose/params/vpatient_params_copy.csv' #MCH

    p = T1DPatientNewSport.withName('adult#001',patient_para_file)

    basal = p._params.u2ss * p._params.BW / 6000  # U/min
    t = []
    CHO = []
    insulin = []
    BG = []
    HR = []
    test=2

    if test==1:
        while p.t < 1300:
            ins =  basal
            carb = 0
            hr=60
            # if p.t == 100:
            #      carb = 60
            #      ins = 60.0 / 6.0 + basal
            if p.t == 115:
                carb = 7
                ins = 00.0 / 6.0 + basal
            # if p.t == 700:
            #     carb = 90
            #     ins = 55.0 / 6.0 + basal
            if p.t > 120 and p.t <210:
                hr=120
            # if p.t > 600 and p.t <630:
            #     hr=90
            # if p.t == 150:
            #     ins = 80.0 / 12.0 + basal
            pat_act = Pat_Action(insulin=ins, CHO=carb, HR=hr)
            t.append(p.t)
            CHO.append(pat_act.CHO)
            insulin.append(pat_act.insulin)
            BG.append(p.observation.Gsub)
            HR.append(pat_act.HR)
            p.step(pat_act)
            # if p.t % 50 ==0:
            #       print(BG[-1])
    else:
        ###########
        ### you have to change t_sec in the get_sce_action function of the Scenario class for this test
        ##########
        scenario = RandomBalancedScenarioSport(bw=p._params.BW, start_time=0, seed=random.randint(0, 1000),
                                          kind=None, restricted=False,
                                          harrison_benedict=True, unrealistic=False,
                                          meal_duration=1, sport_duration=60)
        while p.t < 1800:
            sce_act=scenario.get_sce_action(p.t)
            ins = basal
            if p.t==450:
                ins=16
            if p.t==1100:
                ins=9
            carb = sce_act.meal
            hr = sce_act.sport
            pat_act = Pat_Action(insulin=ins, CHO=carb, HR=hr)
            t.append(p.t)
            CHO.append(pat_act.CHO)
            insulin.append(pat_act.insulin)
            BG.append(p.observation.Gsub)
            HR.append(pat_act.HR)
            p.step(pat_act)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, sharex=True)
    ax[0].set_ylabel('BG')
    ax[1].set_ylabel('CHO')
    ax[2].set_ylabel('Insulin')
    ax[3].set_ylabel('HR')
    ax[0].plot(t, BG)
    ax[1].plot(t, CHO)
    ax[2].plot(t, insulin)
    ax[3].plot(t, HR)

    plt.show()

    print('OK')


