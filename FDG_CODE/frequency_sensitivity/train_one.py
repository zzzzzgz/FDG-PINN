import argparse
from run import HERE, train

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('case')
    parser.add_argument('group', choices='ACDE')
    parser.add_argument('seed', type=int, choices=(1111,2222,3333,4444,5555))
    args = parser.parse_args()
    train(args.case,args.group,args.seed,HERE/'five_seeds'/str(args.seed))
