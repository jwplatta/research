from iron_condor_strategy import IronCondorStrategy

def create_strategy(profit_target):
    return IronCondorStrategy(profit_target=profit_target)