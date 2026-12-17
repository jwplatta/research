from iron_condor_strategy import IronCondorStrategy

def create_strategy(stop_loss_multiple):
    return IronCondorStrategy(stop_loss_multiple=stop_loss_multiple)