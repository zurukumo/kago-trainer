import questionary

from kago_trainer.haihu_parser import HaihuParser
from kago_trainer.mode import Mode

if __name__ == "__main__":
    mode = questionary.select("mode?", choices=[mode.value for mode in Mode]).ask()
    max_data_count = int(questionary.text("max_data_count?", default="200000").ask())
    max_file_count = int(questionary.text("max_file_count?", default="5").ask())
    debug = questionary.confirm("debug?", default=False).ask()

    parser = HaihuParser(mode=Mode(mode), max_data_count=max_data_count, max_file_count=max_file_count, debug=debug)
    parser.run()
