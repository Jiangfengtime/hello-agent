import inspect

# def test_search():
#     def search(query):
#         """根据关键词搜索信息。"""
#         return query
#
#     doc = inspect.getdoc(search)
#     print("获取结果:", doc)


def test_get_weather():
    def get_weather(city):
        """
        查询指定城市的天气。

        Args:
            city: 城市名称

        Returns:
            天气信息
        """

    doc = inspect.getdoc(get_weather)
    lines = doc.split("\n")
    for line in lines:
        line = line.strip()
        if line and not line.startswith("Args:") and not line.startswith("Returns:"):
            print("内容: ", line)
            return line
