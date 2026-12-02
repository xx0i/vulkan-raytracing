#include "application.h"

int main(int argc, char** argv)
{
	bool eval = (argc > 1 && std::string(argv[1]) == "--eval");
	application app;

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