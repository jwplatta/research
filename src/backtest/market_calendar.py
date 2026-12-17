import exchange_calendars as xcals

calendar = xcals.get_calendar("XNYS")

def session_close(trade_date):
    return calendar.session_close(trade_date)