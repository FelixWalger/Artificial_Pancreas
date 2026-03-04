from simglucose.simulation.scenario import Scenario
import numpy as np
from scipy.stats import truncnorm, uniform
from datetime import datetime
import logging
from collections import namedtuple

logger = logging.getLogger(__name__)
Scenario_Action = namedtuple('scenario_action', ['meal','sport'])


def harris_benedict(weight, kind):
    # (min, max, age, weight) #shouldn't that be (min weight, max weight, age, height) ????
    if kind == 'child':
        child_weight_to_age_and_height = [(0, 25.6, 7, 121.9),
                                          (25.6, 28.6, 8, 128),
                                          (28.6, 32, 9, 133.3),
                                          (32, 35.6, 10, 138.4),
                                          (35.6, 39.9, 11, 143.5),
                                          (39.9, np.infty, 12, 149.1)]
        for tup in child_weight_to_age_and_height:
            if weight > tup[0] and weight <= tup[1]:
                age = tup[2]
                height = tup[3]
    elif kind == 'adolescent':
        adolescent_weight_to_age_and_height = [(0, 50.8, 13, 156.2),
                                               (50.8, 56.0, 14, 163.8),
                                               (56.0, 60.8, 15, 170.1),
                                               (60.8, 64.4, 16, 173.4),
                                               (64.4, 66.9, 17, 175.2),
                                               (66.9, 68.9, 18, 175.7),
                                               (68.9, 70.3, 19, 176.5),
                                               (70.3, np.infty, 20, 177)]
        for tup in adolescent_weight_to_age_and_height:
            if weight > tup[0] and weight <= tup[1]:
                age = tup[2]
                height = tup[3]
    else:
        age = 45
        height = 177
    bmr = 66.5 + (13.75 * weight) + (5.003 * height) - (6.755 * age)
    total = ((1.2 * bmr) * 0.45) / 4
    adj = 1.1 + 1.3 + 1.55 + 3 * 0.15  # from old carb calc
    b_ratio = 1.1/adj
    l_ratio = 1.3/adj
    d_ratio = 1.55/adj
    s_ratio = 0.15/adj
    return (total*b_ratio, total*l_ratio, total*d_ratio, total*s_ratio)


class RandomBalancedScenarioSport(Scenario):
    """
    New

    adding sport as part of the scenario, so as the patients_action
    at certain time (in the afternoon) patient does medium intense (90 BPM) or intense (120 BPM) Sport
    """
    def __init__(self, bw, start_time=None, seed=None, weekly=False, kind=None,
                 harrison_benedict=False, restricted=False, unrealistic=False, meal_duration=1,
                 deterministic_meal_size=False, deterministic_meal_time=False, deterministic_meal_occurrence=False,
                 announce_amount_error=0, announce_time_error=0, announce_miss_prob=0,
                 early_announcement=None, announcement_std=0,
                 sport_intensity = 0.6, sport_duration = 30, sport_probability =0.5, sport_time =17
                 ):
        Scenario.__init__(self, start_time=start_time)
        self.kind = kind
        self.bw = bw
        self.day = 0
        self.weekly = weekly
        self.deterministic_meal_size = deterministic_meal_size
        self.deterministic_meal_time = deterministic_meal_time
        self.deterministic_meal_occurrence = deterministic_meal_occurrence
        self.restricted = restricted  # take precident over harrison_benedict
        self.harrison_benedict = harrison_benedict
        self.unrealistic = unrealistic
        self.meal_duration = meal_duration
        self.seed = seed
        self.announce_amount_error = announce_amount_error
        self.announce_time_error = announce_time_error
        self.announce_miss_prob = announce_miss_prob # maybe not here
        self.early_announcement=early_announcement
        self.announcement_std=announcement_std # not used yet
        self.sport_intensity = sport_intensity
        self.sport_duration = sport_duration
        self.sport_probability = sport_probability
        self.sport_time =sport_time


    def get_sce_action(self, t):
        """
        if t=0 create new scenario

        and get the scenario action of exactly time t, that is, heart rate (most of tthe time 60) and the meal amount (most of the time 0)
        :param t: time
        :type t: must be datetime.datetime object
        :return: Scenario Action: dict with meal and sports at that time (minute)
        :rtype:
        """

        #t_sec = t * 60 # if debug/run the t1dpatientNew_HR

        delta_t = t - datetime.combine(t.date(), datetime.min.time()) # time without date
        t_sec = delta_t.total_seconds()

        # if t_sec < 1:
        #     logger.info('Creating new one day scenario (meal and sport) ...')
        #     self.day = self.day % 7
        #     if self.harrison_benedict:
        #         self.scenario= self.create_scenario_harrison_benedict()
        #     else:
        #         self.scenario = self.create_scenario()

        t_min = np.floor(t_sec / 60.0)

        meal=0
        sport=60

        # going to cancel overlapping meals by going with first meal in range
        for idx, time in enumerate(self.scenario['meal']['time']):
            if t_min>=time and t_min<time+self.meal_duration:
                if meal==0:
                    meal = self.scenario['meal']['amount'][idx] / self.meal_duration
        for idx, time in enumerate(self.scenario['sport']['time']):
            if t_min>=time and t_min<time+self.sport_duration:
                    sport = self.scenario['sport']['intensity'][idx]
        return Scenario_Action(meal=meal,sport=sport)

    def get_sce_action_per_step(self, t):
        """
        create scenario

        get full amount of CHO of meals that started in the last 5 minutes

        :param t: time
        :type t: must be datetime.datetime object
        :return: Scenario Action: dict with meal and sports at that time (minute)
        :rtype:
        """

        delta_t = t - datetime.combine(t.date(), datetime.min.time())
        t_sec = delta_t.total_seconds()

        if t_sec < 1:
            logger.info('Creating new one day scenario (meal and sport) ...')
            self.day = self.day % 7
            if self.harrison_benedict:
                self.scenario= self.create_scenario_harrison_benedict()
            else:
                self.scenario = self.create_scenario()

        t_min = np.floor(t_sec / 60.0)

        meal=0
        sport=60

        # going to cancel overlapping meals by going with first meal in range
        for idx, meal_time in enumerate(self.scenario['meal']['time']):
            if t_min<=meal_time and meal_time<t_min+5:
                if meal==0:
                    meal = self.scenario['meal']['amount'][idx]
        for idx, time in enumerate(self.scenario['sport']['time']):
            if t_min>=time and t_min<time+self.sport_duration:
                    sport = self.scenario['sport']['intensity'][idx]

        return meal, sport  # or Scenario_Action(meal=meal,sport=sport)

    def add_sport(self, scenario):
        # Assumptions for now:
        # - sport is always 30 min (maybe 15, 30, 60 or 90 later) which is self.sport_duration (see get_sce_action)
        # - sport time is 16pm (later flexible)
        # - intensity is with a HR of 90 BPM (maybe 90 or 120 or 180-age)
        # - intensity to every other_old time is implicitly given with 60bpm
        if self.random_gen.rand() < self.sport_probability:
            scenario['sport']['time'].append(self.sport_time * 60)
            if self.kind == 'child':
                scenario['sport']['intensity'].append(210*self.sport_intensity)
            elif self.kind == 'adolescent':
                scenario['sport']['intensity'].append(200*self.sport_intensity)
            elif self.kind == 'adult':
                scenario['sport']['intensity'].append(175*self.sport_intensity)
            else:
                scenario['sport']['intensity'].append(180*self.sport_intensity)
        return scenario

    def add_announcement(self, scenario, ameal, tmeal):
        # question: which random should be used? What is the difference?
        # noise_ameal = np.round(np.random.normal(0.72*ameal+10.54, ameal*self.announce_amount_error ))  # Roversi linear model with error
        # noise_ameal = np.round(self.random_gen.normal(ameal, ameal*self.announce_amount_error))
        noise_ameal = np.round(np.random.normal(ameal, ameal * self.announce_amount_error))
        noise_tmeal = np.round(np.random.normal(tmeal, self.announce_time_error))
        # announcement_time=np.round(np.random.normal(tmeal-self.early_announcement, self.announcement_std))
        if np.random.rand() < self.announce_miss_prob:
            scenario['meal']['noise_amount'].append(0)
        else:
            scenario['meal']['noise_amount'].append(noise_ameal)
        scenario['meal']['noise_time'].append(noise_tmeal)
        # scenario['meal']['announcement_time'].append(announcement_time)
        return scenario

    def create_scenario_harrison_benedict(self):
        """
        creat a new one day scenario with harrison-benedikt meal schedual + SPORT
        :return: scenario
        :rtype: dict
        """
        scenario = {'meal': {'time': [], 'amount': [], 'noise_amount':[], 'noise_time':[]}, 'sport': {'time':[], 'intensity':[]}}
        # Probability of taking each meal
        # [breakfast, snack1, lunch, snack2, dinner, snack3]
        prob = [0.95, 0.3, 0.95, 0.3, 0.95, 0.3]
        time_lb = np.array([5, 9, 10, 14, 16, 20]) * 60
        time_ub = np.array([9, 10, 14, 16, 20, 23]) * 60
        time_mu = np.array([7, 9.5, 12, 15, 18, 21.5]) * 60
        time_sigma = np.array([60, 30, 60, 30, 60, 30])
        mu_b, mu_l, mu_d, mu_s = harris_benedict(self.bw, self.kind)
        amount_mu = np.array([mu_b, mu_s, mu_l, mu_s, mu_d, mu_s])
        amount_sigma = amount_mu * 0.15

        for p, tlb, tub, tbar, tsd, mbar, msd in zip(
                prob, time_lb, time_ub, time_mu, time_sigma, amount_mu, amount_sigma):
            if self.random_gen.rand() < p:
                tmeal = np.round(truncnorm.rvs(a=(tlb - tbar) / tsd,
                                               b=(tub - tbar) / tsd,
                                               loc=tbar,
                                               scale=tsd,
                                               random_state=self.random_gen))
                scenario['meal']['time'].append(tmeal)
                ameal = np.round(self.random_gen.normal(mbar, msd))
                scenario['meal']['amount'].append(ameal)

                if self.early_announcement is not None:
                    scenario = self.add_announcement(scenario, ameal, tmeal)
        scenario=self.add_sport(scenario)
        return scenario


    def create_scenario(self):
        """
        simple scenario without meal announcement, without sports and without harrison-Benedikt-Meal-schedule
        :return: scenario
        :rtype: dict with meal
        """

        scenario = {'meal': {'time': [], 'amount': []}}

        # Probability of taking each meal
        # [breakfast, snack1, lunch, snack2, dinner, snack3]
        prob = [0.95, 0.3, 0.95, 0.3, 0.95, 0.3]
        time_lb = np.array([5, 9, 10, 14, 16, 20]) * 60
        time_ub = np.array([9, 10, 14, 16, 20, 23]) * 60
        time_mu = np.array([7, 9.5, 12, 15, 18, 21.5]) * 60
        time_sigma = np.array([60, 30, 60, 30, 60, 30])
        amount_mu = np.array([0.7, 0.15, 1.1, 0.15, 1.25, 0.15]) * self.bw
        amount_sigma = amount_mu * 0.15

        for p, tlb, tub, tbar, tsd, mbar, msd in zip(
                prob, time_lb, time_ub, time_mu, time_sigma,
                amount_mu, amount_sigma):
            if self.random_gen.rand() < p or self.deterministic_meal_occurrence:
                tmeal = np.round(truncnorm.rvs(a=(tlb - tbar) / tsd,
                                               b=(tub - tbar) / tsd,
                                               loc=tbar,
                                               scale=tsd,
                                               random_state=self.random_gen))
                ameal = max(round(self.random_gen.normal(mbar, msd)), 0)
                if self.deterministic_meal_time:
                    tmeal = np.round(tbar)
                if self.deterministic_meal_size:
                    ameal = round(mbar, 0)
                scenario['meal']['time'].append(tmeal)
                scenario['meal']['amount'].append(ameal)

        return scenario

    def reset(self):
        self.random_gen = np.random.RandomState(self.seed)
        self.scenario = self.create_scenario()
        self.day = 0

    @property
    def seed(self):
        return self._seed

    @seed.setter
    def seed(self, seed):
        self._seed = seed
        self.reset()
