"""Reading NSE's two bhavcopy layouts, and the download cache."""

import io
import zipfile

import pandas as pd
import pytest

from vol_arb.data.nse_bhavcopy import (
    COLUMNS,
    NSEBhavcopy,
    bhavcopy_url,
    parse_bhavcopy,
)

OLD = """INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,
FUTIDX,BANKNIFTY,28-Dec-2023,0,XX,48000,48100,47900,48050,48050,900,1,2000,10,20-DEC-2023,
FUTIDX,NIFTY,28-Dec-2023,0,XX,21400,21500,21300,21450.5,21450.5,700,1,12000,-50,20-DEC-2023,
OPTIDX,NIFTY,28-Dec-2023,21000,PE,60,75,55,70.25,70.25,54321,1,300000,1500,20-DEC-2023,
OPTIDX,NIFTY,28-Dec-2023,21000,CE,0,0,0,610,585.4,0,0,0,0,20-DEC-2023,
OPTSTK,NIFTYSTOCK,28-Dec-2023,100,CE,1,1,1,1,1,5,1,10,0,20-DEC-2023,
"""

NEW = """TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4
2024-12-20,2024-12-20,FO,NSE,IDF,1,,NIFTY,,2024-12-26,2024-12-26,,,NIFTY24DECFUT,23900,23950,23500,23600.5,23600,23900,23587.5,23600.5,12000,-50,700,1,1,F1,75,,,,,
2024-12-20,2024-12-20,FO,NSE,IDO,2,,NIFTY,,2024-12-26,2024-12-26,23000.00,PE,NIFTY24DEC23000PE,60,75,55,70.25,70,60,23587.5,70.25,300000,1500,54321,1,1,F1,75,,,,,
2024-12-20,2024-12-20,FO,NSE,STO,3,,RELIANCE,,2024-12-26,2024-12-26,1300.00,CE,RELIANCE24DEC1300CE,1,1,1,1,1,1,1205,1,10,0,5,1,1,F1,500,,,,,
"""


def zipped(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("file.csv", text)
    return buffer.getvalue()


def test_old_layout_keeps_only_the_index():
    frame = parse_bhavcopy(zipped(OLD))
    assert list(frame.columns) == COLUMNS
    assert set(frame["symbol"]) == {"NIFTY"}
    assert list(frame["kind"]) == ["FUT", "OPT", "OPT"]
    put = frame[frame["option_type"] == "PE"].iloc[0]
    assert put["date"] == pd.Timestamp("2023-12-20")
    assert put["expiry"] == pd.Timestamp("2023-12-28")
    assert (put["strike"], put["close"], put["contracts"]) == (21000, 70.25, 54321)
    assert pd.isna(put["underlying"])


def test_misspelt_heading_is_understood():
    """NSE's file for 5 February 2008 says OPTIONTYPE."""
    odd = parse_bhavcopy(zipped(OLD.replace("OPTION_TYP", "OPTIONTYPE")))
    pd.testing.assert_frame_equal(odd, parse_bhavcopy(zipped(OLD)))


def test_two_digit_years_are_understood():
    """NSE's file for 14 May 2012 writes 14-May-12."""
    text = OLD.replace("-2023", "-23")
    assert text != OLD
    pd.testing.assert_frame_equal(parse_bhavcopy(zipped(text)), parse_bhavcopy(zipped(OLD)))


def test_new_layout_gives_the_same_columns():
    frame = parse_bhavcopy(zipped(NEW))
    assert list(frame.columns) == COLUMNS
    future, put = frame[frame["kind"] == "FUT"].iloc[0], frame[frame["kind"] == "OPT"].iloc[0]
    assert (future["strike"], future["option_type"], future["close"]) == (0, "", 23600.5)
    assert put["expiry"] == pd.Timestamp("2024-12-26")
    assert (put["strike"], put["option_type"], put["close"]) == (23000, "PE", 70.25)
    assert (put["underlying"], put["lot_size"], put["contracts"]) == (23587.5, 75, 54321)


def test_several_symbols_can_be_kept():
    assert set(parse_bhavcopy(zipped(OLD), ("NIFTY", "BANKNIFTY"))["symbol"]) == {"NIFTY", "BANKNIFTY"}


def test_unknown_layout_is_an_error():
    with pytest.raises(ValueError, match="unrecognised"):
        parse_bhavcopy(zipped("A,SYMBOL,C\n1,NIFTY,3\n"))


def test_url_follows_the_layout_change():
    assert bhavcopy_url("2024-07-05").endswith("/historical/DERIVATIVES/2024/JUL/fo05JUL2024bhav.csv.zip")
    assert bhavcopy_url("2024-07-08").endswith("/fo/BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip")


class FakeReply:
    def __init__(self, status_code, content=b""):
        self.status_code, self.content = status_code, content


class FakeSession:
    """Serves canned replies by date and counts the requests."""

    def __init__(self, replies):
        self.replies, self.calls = replies, []

    def get(self, url, timeout):
        self.calls.append(url)
        for key, reply in self.replies.items():
            if key in url:
                return reply
        return FakeReply(404)


def client(tmp_path, session):
    nse = NSEBhavcopy(tmp_path, requests_per_second=1000, workers=1)
    nse._session = lambda: session
    return nse


def test_download_caches_files_and_remembers_holidays(tmp_path):
    session = FakeSession({"fo20DEC2023": FakeReply(200, zipped(OLD))})
    nse = client(tmp_path, session)
    report = nse.download("2023-12-20", "2023-12-21")
    assert report.downloaded == 1 and not report.failed
    assert report.no_file == [pd.Timestamp("2023-12-21")]
    assert len(nse.load("2023-12-01", "2023-12-31")) == 3

    asked = len(session.calls)
    again = nse.download("2023-12-20", "2023-12-21")
    assert again.already_cached == 1 and len(session.calls) == asked


def test_index_close_is_fetched_only_when_an_expiry_day_lacks_a_settlement_level(tmp_path):
    index_file = (b"Index Name,Index Date,Open Index Value,Closing Index Value\n"
                  b"Nifty 50,28-12-2023,21715,21778.70\nNifty Bank,28-12-2023,48000,48508.55\n")
    expiry_day = OLD.replace("20-DEC-2023", "28-DEC-2023").replace("70.25,70.25", "70.25,0") \
        .replace("610,585.4", "610,0")
    session = FakeSession({"fo28DEC2023": FakeReply(200, zipped(expiry_day)),
                           "fo20DEC2023": FakeReply(200, zipped(OLD)),
                           "ind_close_all_28122023": FakeReply(200, index_file)})
    nse = client(tmp_path, session)
    assert not nse.download("2023-12-20", "2023-12-20").failed
    assert not any("ind_close" in url for url in session.calls)
    assert not nse.download("2023-12-28", "2023-12-28").failed
    rows = nse.load("2023-12-28", "2023-12-28")
    assert set(rows.loc[rows["kind"] == "OPT", "underlying"]) == {21778.70}


def test_download_stops_when_refused(tmp_path):
    session = FakeSession({"bhav": FakeReply(403)})
    report = client(tmp_path, session).download("2023-12-18", "2023-12-22")
    assert len(report.failed) == 5 and len(session.calls) == 1
    assert not (tmp_path / "no_file").exists()  # a refusal is not a holiday


def test_file_for_the_wrong_day_is_rejected(tmp_path):
    session = FakeSession({"fo21DEC2023": FakeReply(200, zipped(OLD))})
    report = client(tmp_path, session).download("2023-12-21", "2023-12-21")
    assert "holds dates" in report.failed[0][1]
