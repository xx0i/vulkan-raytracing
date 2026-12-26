#include "application.h"

int main(int argc, char** argv)
{
	bool eval = (argc > 1 && std::string(argv[1]) == "--eval");
	application app;

	if (argc == 4 && std::strcmp(argv[1], "--bench") == 0)
	{
		app.benchMode = true;
		app.benchWidth = std::stoul(argv[2]);
		app.benchHeight = std::stoul(argv[3]);
	}

	try
	{
		app.run(eval);
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << std::endl;
		return EXIT_FAILURE;
	}
	return EXIT_SUCCESS;
}