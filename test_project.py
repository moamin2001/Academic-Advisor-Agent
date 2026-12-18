import unittest
import json
from pathlib import Path
import agent
from retrieval import Index

path = next(Path(__file__).parent.glob('data/*.docx'))
index = Index(path.name, path.read_bytes())


def ask(q):
    return agent.preview([dict(role="user",content=q)], index)[0]


class Project(unittest.TestCase):
    def test_attendance(self):
        self.assertIn("75%", ask("What is the minimum attendance requirement?"))

    def test_table(self):
        self.assertIn("CS102 and STAT201", ask("What are the prerequisites for Machine Learning?"))

    def test_registration(self):
        self.assertIn("Statistics", ask("Can I register for Machine Learning if I have not passed Statistics?"))

    def test_credits(self):
        self.assertIn("3 credits", ask("How many credits is Database Systems?"))

    def test_missing(self):
        self.assertEqual(agent.MISSING, ask("What is the university's scholarship policy?"))

    def test_gpa(self):
        self.assertIn("3.35", ask("Calculate my GPA: 3.7 in a 3-credit course and 3.0 in another 3-credit course."))
        self.assertEqual("3.25", agent.calculate_gpa([dict(points=4, credits=1),dict(points=3, credits=3)]))
        for p,c in [(5,1),(3,0),(-1,3)]:
            with self.assertRaises(ValueError):
                agent.calculate_gpa([dict(points=p, credits=c)])

    def test_history(self):
        h = [dict(role="user",content="Hello, my name is Sara. I am a second-year student."),
             dict(role="user",content="What is my name?")]
        self.assertIn("Sara", agent.preview(h,index)[0])
        self.assertNotIn("Sara", agent.preview(h[-1:],index)[0])

    def test_model_protocol(self):
        def mock(messages, temp, limit):
            if messages[-1]["role"] == "user":
                return dict(tool_calls=[dict(id="a",type="function", function=dict(
                    name=agent.SEARCH, arguments=json.dumps(dict(query="attendance"))))])
            self.assertEqual(messages[-1]["tool_call_id"], "a")
            self.assertIn("75%", messages[-1]["content"])
            return dict(content="75% [1]")
        answer, refs, trace = agent.run([dict(role="user", content="attendance?")], index, model=mock)
        self.assertEqual(refs[0]["source"], path.name)
        self.assertEqual(trace, [agent.SEARCH])
