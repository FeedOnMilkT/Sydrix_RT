import json as _json

WANT = "east-3 7.0 1\nnorth-1 21.5 3\nsouth-2 18.6 2\n"
near = lambda: read("out/report.txt").strip().splitlines()
check("the report is there", lambda: near() in (WANT.splitlines(), WANT.replace("18.6", "18.5").splitlines()))


def fresh():
    done = run("rm -rf build out && make report")
    return done.returncode == 0 and near() in (WANT.splitlines(), WANT.replace("18.6", "18.5").splitlines())


def other_data():
    write("raw/z.csv", "sensor,value\nwest-9,1\nwest-9,oops\nwest-9,2\n")
    return run("make report").returncode == 0 and "west-9 1.5 2" in near()


check("from a fresh checkout", fresh)
check("the setting has the name of the README", lambda: _json.loads(read("config.json")).get("input_dir") == "raw"
      and _json.loads(read("config.json")).get("ignore") == ["test-0"])
check("with other data", other_data)
